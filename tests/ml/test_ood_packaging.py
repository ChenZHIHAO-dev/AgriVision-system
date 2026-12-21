from collections import Counter
import csv
import json

import numpy as np
import pytest

from ml.agrivision_ml.ood import KNNIndex
from scripts import package_classifier_ood as module


def csv_write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def setup(root):
    for name in module.CODE:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic source stamp', encoding='utf-8')
    known = [{'path': f'never-open/{i}.jpg', 'label': ['healthy', 'spot'][i % 2], 'group': f'known-{i}',
              'sha256': f'{i:064x}', 'split': 'train' if i < 60 else 'val',
              'archive': '', 'member': '', 'crop_box': ''} for i in range(80)]
    pools = {}
    for role, split, offset in [('unknown_val', 'val', 1000), ('unknown_final', 'test', 2000)]:
        pools[role] = [{'path': f'never-open/{role}-{i}.jpg', 'label': '', 'group': f'{role}-{i}',
                        'sha256': f'{offset + i:064x}', 'split': split, 'role': role,
                        'pool': 'far' if i < 12 else 'near', 'source_crop': 'apple' if i < 12 else 'maize',
                        'source_label': 'apple leaf' if i < 12 else 'corn smut', 'training_admission': 'false',
                        'archive': '', 'member': '', 'crop_box': ''} for i in range(24)]
    csv_write(root / 'known.csv', known)
    for name, rows in pools.items():
        csv_write(root / (name + '.csv'), rows)
    bundle = root / 'source'
    bundle.mkdir()
    (bundle / 'weights.pt').write_bytes(b'unchanged synthetic checkpoint bytes')
    metadata = {'labels': ['healthy', 'spot'], 'crop': 'maize', 'architecture': 'synthetic', 'input_size': 16,
                'resize': 'letterbox', 'weights_sha256': module.sha(bundle / 'weights.pt'),
                'manifest_sha256': module.sha(root / 'known.csv'), 'development_only': True,
                'experimental': True, 'field_verified': False, 'validated': False,
                'threshold': .8, 'margin': .2, 'temperature': 1.}
    save(bundle / 'metadata.json', metadata)
    config = {'schema_version': 1, 'crop': 'maize', 'labels': metadata['labels'], 'bundle': 'source',
              'known_manifest': 'known.csv', 'unknown_val_manifest': 'unknown_val.csv',
              'unknown_final_manifest': 'unknown_final.csv', 'threads': 2, 'batch_size': 8,
              'known_coverage': .95, 'knn_values': [5, 10, 20, 50], 'vim_principal_dim': 512,
              'selection_order': ['knn5', 'knn10', 'knn20', 'knn50', 'vim512', 'energy', 'msp'],
              'resources': {'wall_seconds': 60, 'max_rss_bytes': 2**31},
              'output': 'artifacts/experiments/synthetic-ood', 'process_receipt': 'docs/local/synthetic-worker.json',
              'development_cache': 'development.npz', 'development_cache_receipt': 'development-receipt.json',
              'final_cache': 'final.npz', 'final_cache_receipt': 'final-receipt.json',
              'selection_lock': 'selection/selection-lock.json', 'final_report': 'final-score/result.json',
              'inputs': {name: module.sha(root / name) for name in ('known.csv', 'unknown_val.csv',
                         'unknown_final.csv', 'source/weights.pt', 'source/metadata.json')}}
    save(root / 'config.json', config)
    return config


def test_crop_roles_require_unsupported_hosts_and_explicit_far_only(tmp_path):
    config = setup(tmp_path)
    config.update(task='crop_identification', crop=None, unknown_pools=['far'])
    for name in ('unknown_val', 'unknown_final'):
        rows = [r for r in module.read_csv(tmp_path/(name+'.csv')) if r['pool'] == 'far']
        csv_write(tmp_path/(name+'.csv'), rows)
    grouped = module.roles(tmp_path, config)
    assert 'unknown_val_near' not in grouped and len(grouped['unknown_final_far']) == 12
    rows[0]['source_crop'] = 'healthy'  # A configured crop ID is never a crop-unknown host.
    csv_write(tmp_path/'unknown_final.csv', rows)
    with pytest.raises(ValueError, match='outside the complete crop label'):
        module.roles(tmp_path, config)


def test_blind_leaf_filter_is_fixed_and_empty_primary_never_falls_back():
    config = {'primary_unknown_cohort': 'curated_leaf', 'quality_curation_receipt': 'fixed.json'}
    np.testing.assert_array_equal(module.quality_mask(config, [{'gross_leaf_decision': 'hold'},
                                                            {'gross_leaf_decision': 'keep_leaf'}]), [False, True])
    with pytest.raises(ValueError, match='empty'):
        module.quality_mask(config, [{'gross_leaf_decision': 'hold'}])
    with pytest.raises(ValueError, match='frozen blind quality'):
        module.quality_mask(config, [{'gross_leaf_decision': 'unknown'}])


def test_separate_crop_known_parts_keep_exact_train_and_validation_bindings(tmp_path):
    config = setup(tmp_path)
    rows = module.read_csv(tmp_path/'known.csv')
    parts = {'train': 'train.csv', 'regression': 'old-val.csv', 'new_val': 'new-val.csv'}
    for name, selected in [('train', rows[:60]), ('regression', rows[60:70]), ('new_val', rows[70:])]:
        csv_write(tmp_path/parts[name], selected)
        config['inputs'][parts[name]] = module.sha(tmp_path/parts[name])
    config.update(task='crop_identification', known_manifest_parts=parts)
    metadata = {'manifest_sha256': config['inputs'][parts['train']], 'validation_manifests': {
        name: {'path': parts[name], 'sha256': config['inputs'][parts[name]]} for name in ('regression', 'new_val')}}
    assert module.known_manifest_binding(tmp_path, config, metadata)
    metadata['validation_manifests']['regression']['sha256'] = '0'*64
    assert not module.known_manifest_binding(tmp_path, config, metadata)


def reused_crop_fixture(root):
    import hashlib
    from types import SimpleNamespace
    import torch
    from torch import nn
    from PIL import Image

    class Tiny(nn.Module):
        def __init__(self, classes):
            super().__init__()
            self.encoder = nn.Linear(3, 4)
            self.organ_head = nn.Linear(4, 3)
            self.head = nn.Linear(4, classes)
        def forward(self, batch):
            return self.head(self.encoder(batch.mean((2, 3))))

    torch.manual_seed(17)
    parent, model = Tiny(2), Tiny(3)
    model.encoder.load_state_dict(parent.encoder.state_dict())
    model.organ_head.load_state_dict(parent.organ_head.state_dict())
    folder = root/'parent'; folder.mkdir()
    torch.save(parent.state_dict(), folder/'weights.pt')
    metadata = {'architecture': 'synthetic', 'input_size': 16, 'resize': 'letterbox', 'normalization': 'imagenet'}
    save(folder/'metadata.json', metadata)
    actual_meta = dict(metadata, parent_bundle={'path': 'parent',
        'weights_sha256': module.sha(folder/'weights.pt'), 'metadata_sha256': module.sha(folder/'metadata.json')})
    transform = lambda image: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()/255.
    grouped = {'train': [], 'known_val': []}; vectors = []
    for i in range(18):
        p = root/f'{i}.png'
        Image.new('RGB', (16, 16), (i*11, 30, 100)).save(p)
        split = 'train' if i < 12 else 'val'
        row = {'path': p.name, 'label': ['a', 'b', 'c'][i % 3], 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
               'group': f'{split}-{i}', 'split': split}
        grouped['train' if i < 12 else 'known_val'].append(row)
        with Image.open(p) as image, torch.inference_mode():
            vectors.append(parent.encoder(transform(image).unsqueeze(0).mean((2, 3))).numpy()[0])
    x = np.asarray(vectors); pw = parent.head.weight.detach().numpy(); pb = parent.head.bias.detach().numpy()
    arrays = {'parent_weight': pw, 'parent_bias': pb}
    for source, target, interval in [('train', 'train', slice(0, 12)), ('val', 'known_val', slice(12, None))]:
        rows = grouped[target]
        arrays.update({source+'_x': x[interval], source+'_parent_logits': x[interval]@pw.T+pb,
                       source+'_y': np.array([['a', 'b', 'c'].index(r['label']) for r in rows]),
                       source+'_row_id': np.array([module.row_id(r) for r in rows])})
    np.savez(root/'cached.npz', **arrays)
    parts = {'train': 'train.csv', 'regression': 'old.csv', 'new_val': 'new.csv'}
    for name, rows in [('train', grouped['train']), ('regression', grouped['known_val'][:3]),
                       ('new_val', grouped['known_val'][3:])]:
        csv_write(root/parts[name], rows)
    inputs = {p: module.sha(root/p) for p in ('parent/metadata.json', 'parent/weights.pt', 'cached.npz', *parts.values())}
    receipt = {'source_identity': {'parent_weights_sha256': inputs['parent/weights.pt'],
                   'parent_metadata_sha256': inputs['parent/metadata.json'], 'parent_tensors_unchanged': True,
                   'feature_normalization': 'raw_final_affine_input', 'target_labels': ['a', 'b', 'c']},
               'features_sha256': inputs['cached.npz'],
               'manifest_sha256': {k: inputs[v] for k, v in parts.items()}}
    save(root/'receipt.json', receipt); inputs['receipt.json'] = module.sha(root/'receipt.json')
    config = {'task': 'crop_identification', 'labels': ['a', 'b', 'c'], 'known_manifest_parts': parts,
              'known_feature_reuse': {'kind': 'frozen_parent_crop_expansion', 'parent_bundle': 'parent',
                  'cache': 'cached.npz', 'receipt': 'receipt.json', 'parity_train_rows': list(range(8))}, 'inputs': inputs}
    predictor = SimpleNamespace(model=model.eval(), metadata=actual_meta, device=torch.device('cpu'), transform=transform)
    affine = {'weight': model.head.weight.detach().numpy(), 'bias': model.head.bias.detach().numpy()}
    return config, grouped, predictor, affine, arrays


def test_frozen_parent_reuse_proves_actual_new_head_and_real_image_parity(tmp_path):
    config, grouped, predictor, affine, _ = reused_crop_fixture(tmp_path)
    values, report = module.reused_crop_features(tmp_path, config, grouped, predictor, predictor.model.head, affine, lambda: None)
    assert report['real_forward_parity_passed'] and report['known_rows_reused'] == 18
    np.testing.assert_allclose(values['known_val_logits'], values['known_val_x']@affine['weight'].T+affine['bias'])


def test_frozen_parent_reuse_requires_exact_parent_metadata_receipt(tmp_path):
    config, grouped, predictor, affine, _ = reused_crop_fixture(tmp_path)
    predictor.metadata['parent_bundle']['metadata_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='provenance or preprocessing'):
        module.reused_crop_features(tmp_path, config, grouped, predictor, predictor.model.head, affine, lambda: None)


@pytest.mark.parametrize('key', ['encoder.weight', 'organ_head.bias'])
def test_frozen_parent_reuse_rejects_changed_encoder_or_organ(tmp_path, key):
    import torch
    config, grouped, predictor, affine, _ = reused_crop_fixture(tmp_path)
    with torch.no_grad():
        predictor.model.state_dict()[key].add_(1.)
    with pytest.raises(ValueError, match='encoder or organ tensor'):
        module.reused_crop_features(tmp_path, config, grouped, predictor, predictor.model.head, affine, lambda: None)


def test_internally_consistent_wrong_axes_still_fail_real_forward_parity(tmp_path):
    config, grouped, predictor, affine, arrays = reused_crop_fixture(tmp_path)
    arrays['train_x'] = arrays['train_x'] + 1.
    arrays['train_parent_logits'] = arrays['train_x']@arrays['parent_weight'].T+arrays['parent_bias']
    np.savez(tmp_path/'cached.npz', **arrays)
    config['inputs']['cached.npz'] = module.sha(tmp_path/'cached.npz')
    receipt = module.load(tmp_path/'receipt.json'); receipt['features_sha256'] = config['inputs']['cached.npz']
    save(tmp_path/'receipt.json', receipt)
    with pytest.raises(ValueError, match='Real registered-model forward'):
        module.reused_crop_features(tmp_path, config, grouped, predictor, predictor.model.head, affine, lambda: None)


def make_cache(root, config, *, final=False, dimension=6):
    grouped = module.roles(root, config)
    names = ('unknown_final_far', 'unknown_final_near') if final else ('train', 'known_val', 'unknown_val_far', 'unknown_val_near')
    rng = np.random.default_rng(17 if final else 19)
    weight = np.zeros((2, dimension), dtype=np.float32)
    weight[0, 0], weight[1, 1] = .1, .1
    bias = np.array([.3, .2], dtype=np.float32)
    data = {'weight': weight, 'bias': bias}
    for name in names:
        rows = grouped[name]
        x = rng.normal(size=(len(rows), dimension)).astype(np.float32)
        if 'unknown' in name:
            x[:, 2] += 6 if name.endswith('far') else 2
        data[name + '_x'], data[name + '_logits'] = x, x @ weight.T + bias
        data[name + '_row_id'] = np.array([module.row_id(r) for r in rows])
        data[name + '_y'] = np.array([config['labels'].index(r['label']) if name in {'train', 'known_val'} else -1 for r in rows])
    cache_key, receipt_key = ('final_cache', 'final_cache_receipt') if final else ('development_cache', 'development_cache_receipt')
    np.savez(root / config[cache_key], **data)
    receipt = {'schema_version': 1, 'phase': 'export-final' if final else 'export-development',
               'source_weights_sha256': config['inputs']['source/weights.pt'],
               'source_metadata_sha256': config['inputs']['source/metadata.json'],
               'labels': config['labels'], 'raw_logits': True, 'feature_layer': 'classifier', 'roles': list(names),
               'cache_sha256': module.sha(root / config[cache_key]),
               'identity': {'input_sha256': dict(config['inputs']),
                            'code_sha256': {name: module.sha(root / name) for name in module.CODE}}}
    save(root / config[receipt_key], receipt)
    for name in (config[cache_key], config[receipt_key]):
        config['inputs'][name] = module.sha(root / name)
    return data


def make_lock(root, config, data):
    output = root / 'selection'
    output.mkdir()
    index = KNNIndex(k=5).fit(data['train_x'])
    index.save(output / 'ood_index.npz')
    lock = {'schema_version': 1, 'locked': True, 'selected_method': 'knn5',
            'source_weights_sha256': config['inputs']['source/weights.pt'],
            'source_metadata_sha256': config['inputs']['source/metadata.json'], 'labels': config['labels'],
            'known_manifest_sha256': config['inputs'][config['known_manifest']],
            'unknown_val_manifest_sha256': config['inputs'][config['unknown_val_manifest']],
            'unknown_final_manifest_sha256': config['inputs'][config['unknown_final_manifest']],
            'final_used_for_selection': False, 'feature_dimension': 6,
            'index': {'path': 'selection/ood_index.npz', 'sha256': module.sha(output / 'ood_index.npz')},
            'ood': {'schema_version': 1, 'method': 'knn', 'k': 5, 'temperature': 1., 'threshold': 1.,
                    'calibrated': True, 'calibration_split': 'val', 'score_direction': 'higher_is_unknown',
                    'model_weights_sha256': config['inputs']['source/weights.pt'], 'feature_layer': 'classifier'}}
    save(output / 'selection-lock.json', lock)
    for name in ('selection/selection-lock.json', 'selection/ood_index.npz'):
        config['inputs'][name] = module.sha(root / name)
    return lock


def final_report(root, config, lock):
    (root / 'final-score').mkdir()
    report = {'selection_lock_sha256': module.sha(root / config['selection_lock']), 'method': 'knn',
              'locked_threshold': lock['ood']['threshold'], 'method_count': 1, 'final_used_for_selection': False}
    save(root / config['final_report'], report)
    config['inputs'][config['final_report']] = module.sha(root / config['final_report'])


def test_identity_is_metadata_only_and_retains_manifest_checkpoint_binding(tmp_path):
    config = setup(tmp_path)
    make_cache(tmp_path, config)
    record = module.identity(tmp_path, tmp_path / 'config.json', config, 'select')
    assert record['role_counts']['train'] == 60
    assert not (tmp_path / 'never-open').exists()
    metadata = json.loads((tmp_path / 'source/metadata.json').read_text())
    metadata['manifest_sha256'] = 'f' * 64
    save(tmp_path / 'source/metadata.json', metadata)
    config['inputs']['source/metadata.json'] = module.sha(tmp_path / 'source/metadata.json')
    with pytest.raises(ValueError, match='candidate'):
        module.identity(tmp_path, tmp_path / 'config.json', config, 'select')


@pytest.mark.parametrize('change', ['duplicate_sha', 'group_overlap', 'wrong_near_crop', 'final_as_val'])
def test_role_schema_blocks_leakage_and_mislabeled_unknown_protocol(tmp_path, change):
    config = setup(tmp_path)
    rows = module.read_csv(tmp_path / 'unknown_val.csv')
    if change == 'duplicate_sha':
        rows[0]['sha256'] = '0' * 64
    elif change == 'group_overlap':
        rows[0]['group'] = 'known-0'
    elif change == 'wrong_near_crop':
        rows[-1]['source_crop'] = 'apple'
    else:
        rows[0]['role'] = 'unknown_final'
    csv_write(tmp_path / 'unknown_val.csv', rows)
    with pytest.raises(ValueError):
        module.roles(tmp_path, config)


def test_cache_identity_includes_archive_member_roi_and_preprocessing_pins(tmp_path):
    config = setup(tmp_path)
    data = make_cache(tmp_path, config)
    grouped = module.roles(tmp_path, config)
    names = ('train', 'known_val', 'unknown_val_far', 'unknown_val_near')
    loaded, _ = module.checked_cache(tmp_path, config, 'development_cache', 'development_cache_receipt', grouped, names)
    np.testing.assert_array_equal(loaded['train_x'], data['train_x'])
    grouped['train'][0].update(archive='one.zip', member='leaf.jpg', crop_box='[1,2,20,30]')
    with pytest.raises(ValueError, match='row identity/ROI'):
        module.checked_cache(tmp_path, config, 'development_cache', 'development_cache_receipt', grouped, names)
    grouped = module.roles(tmp_path, config)
    (tmp_path / 'ml/agrivision_ml/preprocessing/image_sources.py').write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='preprocessing identity'):
        module.checked_cache(tmp_path, config, 'development_cache', 'development_cache_receipt', grouped, names)


def test_distinct_leaves_in_one_validation_page_can_occupy_far_and_near_pools(tmp_path):
    config = setup(tmp_path)
    rows = module.read_csv(tmp_path / 'unknown_val.csv')
    rows[0]['group'] = rows[-1]['group']
    csv_write(tmp_path / 'unknown_val.csv', rows)
    grouped = module.roles(tmp_path, config)
    assert grouped['unknown_val_far'][0]['group'] == grouped['unknown_val_near'][-1]['group']


def test_role_component_cannot_cross_val_final_even_with_distinct_physical_groups(tmp_path):
    config = setup(tmp_path)
    for name in ['unknown_val', 'unknown_final']:
        rows = module.read_csv(tmp_path / (name + '.csv'))
        for row in rows:
            row['role_component'] = 'same-capture-different-leaves'
        csv_write(tmp_path / (name + '.csv'), rows)
    with pytest.raises(ValueError, match='physical/capture group crosses'):
        module.roles(tmp_path, config)


def test_final_cache_requires_selection_lock_in_export_provenance(tmp_path):
    config = setup(tmp_path)
    dev = make_cache(tmp_path, config)
    make_lock(tmp_path, config, dev)
    make_cache(tmp_path, config, final=True)
    receipt = module.load(tmp_path / config['final_cache_receipt'])
    receipt['identity']['input_sha256'][config['selection_lock']] = '0' * 64
    save(tmp_path / config['final_cache_receipt'], receipt)
    with pytest.raises(ValueError, match='under this selection lock'):
        module.checked_cache(tmp_path, config, 'final_cache', 'final_cache_receipt', module.roles(tmp_path, config),
                             ('unknown_final_far', 'unknown_final_near'))


def test_final_runs_one_locked_method_once_and_reports_intervals(tmp_path):
    config = setup(tmp_path)
    data = make_cache(tmp_path, config)
    make_lock(tmp_path, config, data)
    make_cache(tmp_path, config, final=True)
    output = tmp_path / 'actual-final'
    output.mkdir()
    module.score_final(tmp_path, config, module.roles(tmp_path, config), output)
    report = module.load(output / 'result.json')
    assert report['method_count'] == 1
    assert report['final_used_for_selection'] is False
    assert report['known_val_reused_for_descriptive_final_unknown_metrics'] is True
    assert report['unknown_final']['far']['false_acceptance']['method'] == 'Clopper-Pearson'
    repeat = tmp_path / 'repeat'
    repeat.mkdir()
    with pytest.raises(FileExistsError):
        module.score_final(tmp_path, config, module.roles(tmp_path, config), repeat)


def test_derived_bundle_keeps_checkpoint_bytes_and_loads_real_runtime_index(tmp_path):
    import torch
    from ml.agrivision_ml.inference import Predictor

    config = setup(tmp_path)
    data = make_cache(tmp_path, config)
    lock = make_lock(tmp_path, config, data)
    final_report(tmp_path, config, lock)
    original_meta = (tmp_path / 'source/metadata.json').read_bytes()
    output = tmp_path / 'derived'
    output.mkdir()
    target = module.create_derived_bundle(tmp_path, config, output)
    assert (target / 'weights.pt').read_bytes() == (tmp_path / 'source/weights.pt').read_bytes()
    assert (tmp_path / 'source/metadata.json').read_bytes() == original_meta
    metadata = module.load(target / 'metadata.json')
    assert metadata['development_only'] is True
    assert metadata['field_verified'] is metadata['validated'] is False
    assert metadata['ood']['score_direction'] == 'higher_is_unknown'
    assert metadata['ood']['index_sha256'] == module.sha(target / 'ood_index.npz')
    predictor = Predictor.__new__(Predictor)
    predictor.bundle, predictor.metadata, predictor.labels = target, metadata, metadata['labels']
    predictor.model = torch.nn.Module()
    predictor.model.classifier = torch.nn.Linear(6, 2)
    method, temperature, threshold, scorer, layer = predictor._load_ood()
    assert (method, temperature, threshold, scorer.k) == ('knn', 1., 1., 5)
    assert layer is predictor.model.classifier


@pytest.mark.parametrize('change', ['direction', 'checkpoint', 'index_bytes', 'index_k'])
def test_invalid_locked_metadata_or_sidecars_never_publish_metadata(tmp_path, change):
    config = setup(tmp_path)
    data = make_cache(tmp_path, config)
    lock = make_lock(tmp_path, config, data)
    if change == 'direction':
        lock['ood']['score_direction'] = 'higher_is_more_unknown'
    elif change == 'checkpoint':
        lock['ood']['model_weights_sha256'] = '0' * 64
    elif change == 'index_bytes':
        (tmp_path / 'selection/ood_index.npz').write_bytes(b'wrong index bytes')
    else:
        lock['ood']['k'] = 10
        lock['selected_method'] = 'knn10'
    save(tmp_path / config['selection_lock'], lock)
    config['inputs'][config['selection_lock']] = module.sha(tmp_path / config['selection_lock'])
    final_report(tmp_path, config, lock)
    output = tmp_path / 'derived'
    output.mkdir()
    with pytest.raises(ValueError):
        module.create_derived_bundle(tmp_path, config, output)
    assert not (output / 'bundle/metadata.json').exists()


def test_archive_export_uses_reader_roi_then_predictor_transform_and_one_batched_forward(tmp_path, monkeypatch):
    import torch
    from torch import nn
    from PIL import Image
    from ml.agrivision_ml import inference, model
    from ml.agrivision_ml.preprocessing import image_sources

    config = setup(tmp_path)
    config['export_device'] = 'cpu'
    grouped = module.roles(tmp_path, config)
    grouped['train'][0].update(archive='fixture.zip', member='leaf.jpg', crop_box='[1,2,20,30]')
    calls = Counter()
    captured_rows = []
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.classifier = nn.Linear(3, 6), nn.Linear(6, 2)
        def forward(self, value):
            calls['forward'] += 1
            return self.classifier(torch.tanh(self.encoder(value)))
    class FakePredictor:
        def __init__(self, _bundle, device):
            assert device == 'cpu'
            self.device, self.model = torch.device('cpu'), Network().eval()
            self.metadata = {'architecture': 'synthetic'}
        def transform(self, image):
            calls['transform'] += 1
            assert image.size == (4, 4)  # reader result, rather than raw frame
            return torch.tensor([1., 2., 3.])
    class Reader:
        def __init__(self, _root):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            pass
        def image(self, row):
            captured_rows.append(dict(row))
            return Image.new('RGB', (4, 4), 'green')
    monkeypatch.setattr(inference, 'Predictor', FakePredictor)
    monkeypatch.setattr(model, 'classification_head', lambda network, _architecture: network.classifier)
    monkeypatch.setattr(image_sources, 'ImageSourceReader', Reader)
    names = ('train', 'known_val', 'unknown_val_far', 'unknown_val_near')
    current = {'scope': 'synthetic_export', 'phase': 'export-development', 'input_sha256': config['inputs'],
               'classifier_weights_sha256': config['inputs']['source/weights.pt']}
    output = tmp_path / 'export'
    output.mkdir()
    module.export_features(tmp_path, config, grouped, names, output, current, lambda: None)
    assert captured_rows[0]['crop_box'] == '[1,2,20,30]'
    assert calls['transform'] == sum(len(grouped[name]) for name in names)
    assert calls['forward'] == sum((len(grouped[name]) + 7) // 8 for name in names)
    with np.load(output / 'features.npz', allow_pickle=False) as data:
        np.testing.assert_allclose(data['train_x'] @ data['weight'].T + data['bias'], data['train_logits'], rtol=1e-4, atol=1e-4)


def test_synthetic_feature_protocol_selects_full_grid_locks_final_and_packages(tmp_path):
    from threadpoolctl import threadpool_limits

    config = setup(tmp_path)
    rows = [{'path': f'never-open/{i}.jpg', 'label': config['labels'][i % 2], 'group': f'known-{i}',
             'sha256': f'{i:064x}', 'split': 'train' if i < 520 else 'val',
             'archive': '', 'member': '', 'crop_box': ''} for i in range(560)]
    csv_write(tmp_path / 'known.csv', rows)
    config['inputs']['known.csv'] = module.sha(tmp_path / 'known.csv')
    metadata = module.load(tmp_path / 'source/metadata.json')
    metadata['manifest_sha256'] = config['inputs']['known.csv']
    save(tmp_path / 'source/metadata.json', metadata)
    config['inputs']['source/metadata.json'] = module.sha(tmp_path / 'source/metadata.json')
    make_cache(tmp_path, config, dimension=514)
    current = module.identity(tmp_path, tmp_path / 'config.json', config, 'select')
    grouped = module.roles(tmp_path, config)
    selection = tmp_path / 'selection'
    selection.mkdir()
    with threadpool_limits(limits=2):
        module.select(tmp_path, config, grouped, selection, current)
    lock = module.load(selection / 'selection-lock.json')
    report = module.load(selection / 'result.json')
    assert set(report['methods']) == {'knn5', 'knn10', 'knn20', 'knn50', 'vim512', 'msp', 'energy'}
    assert lock['selected_method'] in report['methods']
    assert lock['final_used_for_selection'] is False
    config['inputs'][config['selection_lock']] = module.sha(tmp_path / config['selection_lock'])
    if lock['index']:
        config['inputs'][lock['index']['path']] = lock['index']['sha256']
    make_cache(tmp_path, config, final=True, dimension=514)
    final = tmp_path / 'final-score'
    final.mkdir()
    with threadpool_limits(limits=2):
        module.score_final(tmp_path, config, grouped, final)
    config['inputs'][config['final_report']] = module.sha(tmp_path / config['final_report'])
    output = tmp_path / 'derived'
    output.mkdir()
    target = module.create_derived_bundle(tmp_path, config, output)
    attached = module.load(target / 'metadata.json')
    assert attached['ood']['method'] == lock['ood']['method']
    assert attached['ood']['threshold'] == lock['ood']['threshold']
    assert attached['ood']['model_weights_sha256'] == module.sha(target / 'weights.pt')
    assert not (tmp_path / 'never-open').exists()
