import csv
import json

import numpy as np
import pytest

from scripts import compare_classifier_ood as module


def csv_file(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def setup_plan(tmp_path, monkeypatch):
    rows = [{'path': f'{split}-{label}', 'label': label, 'group': f'{split}-{label}',
             'sha256': f'{i:064x}', 'split': split}
            for i, (split, label) in enumerate((('train', 'a'), ('train', 'b'), ('val', 'a'), ('val', 'b')))]
    csv_file(tmp_path / 'manifest.csv', rows)
    pool = [{'path': 'unknown.jpg', 'sha256': 'f' * 64, 'source_species_id': 'apple',
             'role': 'development_unknown', 'training_admission': 'false', 'organ': 'leaf_proxy'}]
    csv_file(tmp_path / 'unknown.csv', pool)
    (tmp_path / 'bundle').mkdir()
    (tmp_path / 'bundle/weights.pt').write_bytes(b'not loaded by metadata identity')
    metadata = {'labels': ['a', 'b'], 'crop': 'radish', 'manifest_sha256': module.sha(tmp_path / 'manifest.csv'),
                'weights_sha256': module.sha(tmp_path / 'bundle/weights.pt'), 'threshold': .8,
                'margin': .2, 'temperature': 1., 'development_only': True}
    (tmp_path / 'bundle/metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (tmp_path / 'cache.npz').write_bytes(b'not loaded by metadata identity')
    (tmp_path / 'probe.py').write_text('synthetic', encoding='utf-8')
    monkeypatch.setattr(module, 'CODE', ('probe.py',))
    config = {'device': 'cpu', 'threads': 2, 'unknown_role': 'development_unknown', 'labels': ['a', 'b'],
              'bundle': 'bundle', 'manifest': 'manifest.csv', 'unknown_manifest': 'unknown.csv',
              'known_predictions': 'cache.npz', 'manifest_sha256': metadata['manifest_sha256'],
              'counts': {'train': 2, 'val': 2, 'unknown': 1}, 'confidence_threshold': .8, 'confidence_margin': .2,
              'inputs': {p: module.sha(tmp_path / p) for p in ('manifest.csv', 'unknown.csv', 'cache.npz',
                                                            'bundle/weights.pt', 'bundle/metadata.json')}}
    config_path = tmp_path / 'config.json'; config_path.write_text(json.dumps(config), encoding='utf-8')
    return config_path, config, rows, pool


def test_identity_is_metadata_only_and_cpu_fixed(tmp_path, monkeypatch):
    path, config, _, _ = setup_plan(tmp_path, monkeypatch)
    record = module.identity(tmp_path, path, config)
    assert record['input_sha256'] == config['inputs']
    assert not (tmp_path / 'unknown.jpg').exists()
    config['device'] = 'cuda'
    with pytest.raises(ValueError, match='CPU2'):
        module.identity(tmp_path, path, config)


def test_pool_cannot_reuse_known_crop_or_training_admission(tmp_path, monkeypatch):
    path, config, _, pool = setup_plan(tmp_path, monkeypatch)
    pool[0]['source_species_id'] = 'radish'
    csv_file(tmp_path / 'unknown.csv', pool)
    config['inputs']['unknown.csv'] = module.sha(tmp_path / 'unknown.csv')
    with pytest.raises(ValueError, match='non-crop'):
        module.identity(tmp_path, path, config)


def test_cached_predictions_have_exact_original_order_without_final_arrays(tmp_path):
    rows = [{'path': f'{s}-{i}', 'group': f'{s}-{i}', 'sha256': f'{s}-{i}', 'label': label, 'split': s}
            for s in ('train', 'val') for i, label in enumerate(('a', 'b'))]
    data = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        data.update({split + '_x': np.eye(2), split + '_y': np.array([0, 1]), split + '_logits': np.eye(2)})
        data.update({split + suffix: np.array([r[field] for r in selected])
                     for suffix, field in (('_sha256', 'sha256'), ('_path', 'path'), ('_group', 'group'))})
    path = tmp_path / 'predictions.npz'; np.savez(path, **data)
    result = module.known_cache(path, rows, ['a', 'b'])
    np.testing.assert_array_equal(result['train_x'], np.eye(2))
    data['val_sha256'] = data['val_sha256'][::-1]; np.savez(path, **data)
    with pytest.raises(ValueError, match='identity/order'):
        module.known_cache(path, rows, ['a', 'b'])
    data['test_x'] = np.eye(2); np.savez(path, **data)
    with pytest.raises(ValueError, match='exact train/val'):
        module.known_cache(path, rows, ['a', 'b'])


@pytest.mark.parametrize('sequential', [False, True])
def test_final_affine_hook_reconstructs_real_classifier_logits(sequential):
    import torch
    from torch import nn
    from torch.nn import functional as functional

    if sequential:
        classifier = nn.Sequential(nn.LayerNorm((3, 1, 1)), nn.Flatten(1), nn.Linear(3, 2))
        value = torch.tensor([[[[1.]], [[3.]], [[7.]]], [[[2.]], [[8.]], [[4.]]]])
        expected_input = classifier[1](classifier[0](value))
    else:
        classifier = nn.Linear(3, 2)
        value = torch.tensor([[1., 3., 7.], [2., 8., 4.]])
        expected_input = value
    head = module.final_affine_layer(classifier)
    captured = []
    handle = head.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0].detach().clone()))
    try:
        logits = classifier(value)
    finally:
        handle.remove()
    assert len(captured) == 1
    assert captured[0].shape == (2, head.in_features)
    torch.testing.assert_close(captured[0], expected_input, rtol=0, atol=0)
    torch.testing.assert_close(functional.linear(captured[0], head.weight, head.bias), logits, rtol=0, atol=0)
    if sequential:
        assert captured[0].shape != value.shape


def test_missing_final_affine_fails_explicitly():
    from torch import nn

    with pytest.raises(ValueError, match='no final Linear'):
        module.final_affine_layer(nn.Sequential(nn.Flatten(1)))
