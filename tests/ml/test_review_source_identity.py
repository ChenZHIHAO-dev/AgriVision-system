"""The shared reviewer check is part of every execution identity and source snapshot.

Each entry below is driven on CPU with synthetic inputs: no model is built, no
image is decoded and no GPU is requested.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import pytest

from ml.agrivision_ml import controlled_experiment, foreground_cache, teacher_features
from scripts import (adapt_cached_heads, cache_public_backbone, classification_ladder, compare_classifier_ood,
                     crop_expansion_heads, export_owner_local_trial, fit_raw_backbone_head, maize_calibration,
                     package_classifier_ood)

REPO = Path(__file__).resolve().parents[2]
REVIEW = 'ml/agrivision_ml/review.py'
LEGACY = 'independent_gpt_6_1_sol'
CODE_ENTRIES = {
    'foreground_cache': foreground_cache, 'teacher_features': teacher_features,
    'adapt_cached_heads': adapt_cached_heads, 'cache_public_backbone': cache_public_backbone,
    'classification_ladder': classification_ladder, 'compare_classifier_ood': compare_classifier_ood,
    'crop_expansion_heads': crop_expansion_heads, 'export_owner_local_trial': export_owner_local_trial,
    'fit_raw_backbone_head': fit_raw_backbone_head, 'package_classifier_ood': package_classifier_ood,
    'controlled_experiment': controlled_experiment,
}
# Entries whose identity function can be computed from a small synthetic configuration.
IDENTITY_ENTRIES = ('foreground_cache', 'teacher_features', 'adapt_cached_heads', 'cache_public_backbone',
                    'classification_ladder', 'compare_classifier_ood', 'export_owner_local_trial',
                    'maize_calibration', 'controlled_experiment')
# controlled_experiment reads its approval from the frozen dataset instead of an --approval file,
# so its refusal and snapshot are covered in test_controlled_experiment.py rather than below.
# Entries whose approval check and snapshot are reachable through main() without a model.
SNAPSHOT_ENTRIES = ('compare_classifier_ood', 'adapt_cached_heads', 'cache_public_backbone',
                    'export_owner_local_trial', 'maize_calibration')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(root, names):
    """Copy the real source files an entry hashes into the synthetic repository root."""
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO / name).read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def csv_file(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def approval(identity):
    return {'reviewer': LEGACY, 'decision': 'approved', 'conditions_satisfied': True, 'identity': identity}


def prepare(entry, root, monkeypatch):
    """Return (identity function, command line, output folder) for one entry."""
    stamp(root, CODE_ENTRIES[entry].CODE if entry in CODE_ENTRIES else (REVIEW,))
    config_path = root / 'config.json'
    if entry == 'foreground_cache':
        (root / 'weights.onnx').write_bytes(b'synthetic graph')
        save(config_path, {'weights': 'weights.onnx', 'weights_sha256': sha(root / 'weights.onnx'),
                           'audit_inputs': {}, 'manifest_sha256': 'm' * 64})
        monkeypatch.setattr(foreground_cache, 'rows_for_plan', lambda *_: None)
        monkeypatch.setattr(foreground_cache, 'version', lambda _name: 'synthetic')
        return (lambda: foreground_cache.identity(root, config_path, json.loads(config_path.read_text()))), None, None
    if entry == 'teacher_features':
        (root / 'weights.pt').write_bytes(b'synthetic checkpoint')
        (root / 'features.npz').write_bytes(b'synthetic feature cache')
        config = save(config_path, {'teacher': 'dinov2', 'weights': 'weights.pt', 'weights_sha256': sha(root / 'weights.pt'),
                                    'feature_input': {'path': 'features.npz', 'sha256': sha(root / 'features.npz')},
                                    'manifest_sha256': 'm' * 64, 'output': 'artifacts/experiments/teacher'})
        monkeypatch.setattr(teacher_features, 'rows_for_plan', lambda *_: None)
        return (lambda: teacher_features.identity(root, config_path, json.loads(config.read_text()), 'fit')), None, None
    if entry == 'adapt_cached_heads':
        for name in ('initial.npz', 'initial.json'):
            (root / name).write_bytes(b'synthetic ' + name.encode())
        (root / 'source-plan.json').write_bytes(b'{}')
        save(config_path, {'device': 'cpu', 'threads': 2, 'initial_head': 'initial.npz',
                           'source_plan': {'path': 'source-plan.json', 'sha256': sha(root / 'source-plan.json')},
                           'initial_metadata': 'initial.json',
                           'inputs': {name: sha(root / name) for name in ('initial.npz', 'initial.json')},
                           'output': 'artifacts/experiments/heads'})
        monkeypatch.setattr(adapt_cached_heads, 'source_plan', lambda *_: (root / 'source-plan.json', {}))
        monkeypatch.setattr(adapt_cached_heads, 'execute', lambda *_: None)
        monkeypatch.setattr(teacher_features, 'identity', lambda *_: {'code_sha256': {}})
        return (lambda: adapt_cached_heads.identity(root, config_path, json.loads(config_path.read_text()),
                                                    'linear-probe')), ['--phase', 'linear-probe'], 'artifacts/experiments/heads/linear-probe'
    if entry == 'cache_public_backbone':
        rows = [{'path': f'{i}.png', 'label': 'ab'[i % 2], 'group': f'group-{i}', 'sha256': f'{i:064x}',
                 'split': 'train' if i < 2 else 'val'} for i in range(4)]
        for row in rows:
            (root / row['path']).write_bytes(b'synthetic image')
        csv_file(root / 'manifest.csv', rows)
        csv_file(root / 'sources.csv', [dict(row, source='synthetic', role='baseline') for row in rows])
        for name in ('weights.pt', 'proposal.json'):
            (root / name).write_bytes(b'synthetic ' + name.encode())
        pinned = ('manifest.csv', 'sources.csv', 'weights.pt', 'proposal.json')
        save(config_path, {'architecture': 'dinov2_vitb14_reg4', 'input_size': 224, 'batch_size': 8, 'threads': 2,
                           'resize': 'letterbox', 'feature_normalization': 'raw_final_affine_input',
                           'manifest': 'manifest.csv', 'sources': 'sources.csv', 'weights': 'weights.pt',
                           'proposal': 'proposal.json', 'inputs': {name: sha(root / name) for name in pinned},
                           'labels': ['a', 'b'], 'counts': {'train': 2, 'val': 2}, 'archives': {},
                           'resources': {'seconds': 60, 'max_rss_bytes': 10 ** 12},
                           'process_receipt': 'docs/local/raw-worker.json', 'output': 'artifacts/experiments/raw'})
        monkeypatch.setattr(cache_public_backbone, 'extract', lambda *_: None)
        return (lambda: cache_public_backbone.identity(root, config_path, json.loads(config_path.read_text()))), [], 'artifacts/experiments/raw'
    if entry == 'classification_ladder':
        save(config_path, {'inputs': {}, 'pretrained': {}, 'output': 'artifacts/experiments/ladder'})
        monkeypatch.setattr(classification_ladder, 'ROOT', root)
        monkeypatch.setattr(classification_ladder, 'radish_five_plan', lambda _: ([], {}))
        return (lambda: classification_ladder.identity(config_path, json.loads(config_path.read_text()), 'prepare')), None, None
    if entry == 'compare_classifier_ood':
        rows = [{'path': f'{split}-{label}', 'label': label, 'group': f'{split}-{label}', 'sha256': f'{i:064x}',
                 'split': split}
                for i, (split, label) in enumerate((('train', 'a'), ('train', 'b'), ('val', 'a'), ('val', 'b')))]
        csv_file(root / 'manifest.csv', rows)
        csv_file(root / 'unknown.csv', [{'path': 'unknown.jpg', 'sha256': 'f' * 64, 'source_species_id': 'apple',
                                         'role': 'development_unknown', 'training_admission': 'false',
                                         'organ': 'leaf_proxy'}])
        (root / 'bundle').mkdir()
        (root / 'bundle/weights.pt').write_bytes(b'synthetic checkpoint')
        (root / 'cache.npz').write_bytes(b'synthetic cache')
        save(root / 'bundle/metadata.json',
             {'labels': ['a', 'b'], 'crop': 'radish', 'manifest_sha256': sha(root / 'manifest.csv'),
              'weights_sha256': sha(root / 'bundle/weights.pt'), 'threshold': .8, 'margin': .2, 'temperature': 1.,
              'development_only': True})
        pinned = ('manifest.csv', 'unknown.csv', 'cache.npz', 'bundle/weights.pt', 'bundle/metadata.json')
        save(config_path, {'device': 'cpu', 'threads': 2, 'unknown_role': 'development_unknown', 'labels': ['a', 'b'],
                           'bundle': 'bundle', 'manifest': 'manifest.csv', 'unknown_manifest': 'unknown.csv',
                           'known_predictions': 'cache.npz', 'manifest_sha256': sha(root / 'manifest.csv'),
                           'counts': {'train': 2, 'val': 2, 'unknown': 1}, 'confidence_threshold': .8,
                           'confidence_margin': .2, 'inputs': {name: sha(root / name) for name in pinned},
                           'output': 'artifacts/experiments/ood'})
        monkeypatch.setattr(compare_classifier_ood, 'execute', lambda *_: None)
        return (lambda: compare_classifier_ood.identity(root, config_path, json.loads(config_path.read_text()))), [], 'artifacts/experiments/ood'
    if entry == 'export_owner_local_trial':
        save(config_path, {'schema_version': 1, 'inputs': {}, 'trials': {}, 'references': {},
                           'output': 'artifacts/experiments/trial', 'isolated_runtime': 'docs/local/trial-runtime',
                           'process_receipt': 'docs/local/trial-worker.json',
                           'resources': {'wall_seconds': 60, 'max_rss_bytes': 10 ** 12}})
        # No real trial bundle is needed: the plan only contributes input bindings, not source hashes.
        monkeypatch.setattr(export_owner_local_trial, 'plan', lambda *_: {})
        def exported(root, config, _approval, _path, _guard):
            (root / config['output']).mkdir(parents=True, exist_ok=True)
            return {}
        monkeypatch.setattr(export_owner_local_trial, 'export', exported)
        return (lambda: export_owner_local_trial.identity(root, config_path, json.loads(config_path.read_text()))), [], 'artifacts/experiments/trial'
    if entry == 'maize_calibration':
        save(config_path, {'pins': {}, 'image_cache': {'data': 'pixels.npy'}, 'labels': ['a', 'b', 'c', 'd'],
                           'resources': {'bias': {'wall_seconds': 60, 'max_rss_bytes': 10 ** 12}}, 'policy': {},
                           'process_receipts': {'bias': 'docs/local/bias-worker.json'},
                           'output': 'artifacts/experiments/calibration', 'environment': {}})
        monkeypatch.setattr(maize_calibration, 'ROOT', root)
        monkeypatch.setattr(maize_calibration, 'execute_bias', lambda *_: {})
        return (lambda: maize_calibration.identity(config_path, json.loads(config_path.read_text()), 'bias')), ['--phase', 'bias'], 'artifacts/experiments/calibration/bias'
    if entry == 'controlled_experiment':
        # The configured experiment loads a full configuration; only its label names need to exist.
        stamp(root, ('configs/labels/maize.json',))
        save(config_path, json.loads((REPO / 'configs/experiments/maize-c0-clean-baseline.json').read_text(encoding='utf-8')))
        # The entry hashes the modules it has loaded and refuses modules outside the repository root;
        # that refusal is covered in test_controlled_experiment.py. Here the stamped copies stand in
        # for the loaded modules, so that only the review module differs between the two identities.
        monkeypatch.setattr(controlled_experiment, 'executed_sources', lambda: {
            name: (root / name).resolve() for name in controlled_experiment.CODE})
        def identity():
            config, checksum = controlled_experiment.load_config(config_path, root=root)
            # This test isolates source identity; rights and denominator validation use full fixtures elsewhere.
            return controlled_experiment.approval_identity(
                config, checksum, controlled_experiment.source_hashes(root),
                controlled_experiment.weights_provenance(config, root, config['line']), config['line'],
                {'records': {}}, {'denominator_sha256': 'source-identity-test-fixture'})
        return identity, None, None
    raise AssertionError(entry)


def run_main(entry, root, monkeypatch, argv, approval_path, output):
    module = CODE_ENTRIES.get(entry, maize_calibration)
    monkeypatch.setattr(module, 'ROOT', root)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, 'argv', [entry, '--config', 'config.json', '--execute', '--approval', 'approval.json', *argv])
    # A refused run leaves its worker receipt and output folder behind; each run needs fresh ones.
    (root / 'docs/local').mkdir(parents=True, exist_ok=True)
    for receipt in (root / 'docs/local').glob('*.json'):
        receipt.unlink()
    shutil.rmtree(root / output, ignore_errors=True)
    (root / 'artifacts').mkdir(exist_ok=True)
    with zipfile.ZipFile(root / 'artifacts/history.zip', 'w'):
        pass
    module.main()


def review_hash(identity):
    return identity.get('code_sha256', {}).get(REVIEW, identity.get('review_sha256'))


@pytest.mark.parametrize('entry', CODE_ENTRIES)
def test_every_source_list_names_the_shared_review_module(entry):
    assert REVIEW in CODE_ENTRIES[entry].CODE
    if entry == 'fit_raw_backbone_head':
        # The raw head fit inherits the encoder list instead of keeping a second copy.
        assert set(fit_raw_backbone_head.CODE) > set(cache_public_backbone.CODE)


@pytest.mark.parametrize('entry', IDENTITY_ENTRIES)
def test_changing_only_the_review_module_changes_the_execution_identity(entry, tmp_path, monkeypatch):
    identity, *_ = prepare(entry, tmp_path, monkeypatch)
    before = identity()
    (tmp_path / REVIEW).write_bytes((tmp_path / REVIEW).read_bytes() + b'\n# reviewed logic changed\n')
    after = identity()
    assert before != after and review_hash(before) != review_hash(after)
    assert review_hash(after) == sha(tmp_path / REVIEW)
    if 'code_sha256' in before:
        # No other source file changed, so no other recorded hash may differ.
        assert {k: v for k, v in before['code_sha256'].items() if k != REVIEW} == {
            k: v for k, v in after['code_sha256'].items() if k != REVIEW}


@pytest.mark.parametrize('entry', SNAPSHOT_ENTRIES)
def test_old_approval_is_rejected_and_the_snapshot_keeps_the_review_module(entry, tmp_path, monkeypatch):
    identity, argv, output = prepare(entry, tmp_path, monkeypatch)
    approval_path = save(tmp_path / 'approval.json', approval(identity()))
    (tmp_path / REVIEW).write_bytes((tmp_path / REVIEW).read_bytes() + b'\n# reviewed logic changed\n')
    with pytest.raises((PermissionError, ValueError), match='approval|review'):
        run_main(entry, tmp_path, monkeypatch, argv, approval_path, output)
    assert not (tmp_path / output / 'source.zip').exists()
    save(approval_path, approval(identity()))
    run_main(entry, tmp_path, monkeypatch, argv, approval_path, output)
    with zipfile.ZipFile(tmp_path / output / 'source.zip') as archive:
        names = archive.namelist()
        archived = hashlib.sha256(archive.read(REVIEW)).hexdigest()
    assert REVIEW in names
    assert archived == review_hash(identity())


def test_ladder_rejects_an_approval_signed_before_the_review_module_changed(tmp_path, monkeypatch):
    identity, *_ = prepare('classification_ladder', tmp_path, monkeypatch)
    before = identity()
    receipt = approval(before)
    classification_ladder.require_approval(receipt, before)
    (tmp_path / REVIEW).write_bytes((tmp_path / REVIEW).read_bytes() + b'\n# reviewed logic changed\n')
    current = identity()
    assert current != before and review_hash(current) != review_hash(before)
    for check in (classification_ladder.require_approval, teacher_features.require_approval):
        with pytest.raises(PermissionError):
            check(receipt, current)
    with pytest.raises(ValueError, match='[Aa]pproval'):
        classification_ladder.source_snapshot(tmp_path / 'config.json', json.loads((tmp_path / 'config.json').read_text()), receipt['identity'])
    snapshot = classification_ladder.source_snapshot(tmp_path / 'config.json', json.loads((tmp_path / 'config.json').read_text()), current)
    assert snapshot['files'][REVIEW] == sha(tmp_path / REVIEW)


def test_teacher_features_approval_binds_the_review_module(tmp_path, monkeypatch):
    identity, *_ = prepare('teacher_features', tmp_path, monkeypatch)
    before = identity()
    (tmp_path / REVIEW).write_bytes((tmp_path / REVIEW).read_bytes() + b'\n# reviewed logic changed\n')
    teacher_features.require_approval(approval(identity()), identity())
    with pytest.raises(PermissionError):
        teacher_features.require_approval(approval(before), identity())
