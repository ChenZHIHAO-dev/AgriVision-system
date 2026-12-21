"""Archive inputs and field selection exercise the actual shared training path."""
import csv
import hashlib
from io import BytesIO
import json
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from ml.agrivision_ml.sampling import damp_group_weights
from ml.agrivision_ml.teacher_features import selection_score, validation_metrics
from ml.agrivision_ml.train import Images, distillation_inputs


def test_train_dataset_uses_archive_crop_pixels_without_extracting(tmp_path):
    image = Image.fromarray(np.arange(80 * 96 * 3, dtype=np.uint8).reshape(80, 96, 3))
    data = BytesIO()
    image.save(data, format='PNG')
    content = data.getvalue()
    with zipfile.ZipFile(tmp_path / 'photos.zip', 'w') as archive:
        archive.writestr('leaf.png', content)
    row = {'path': 'photos.zip!/leaf.png', 'archive': 'photos.zip', 'member': 'leaf.png',
           'sha256': hashlib.sha256(content).hexdigest(), 'crop_box': '[8,12,64,72]',
           'label': 'healthy', 'split': 'train', 'group': 'frame-1'}
    dataset = Images(tmp_path, [row], ['healthy'], 64, resize='letterbox')
    actual, label = dataset[0]
    expected = dataset.transform(image.crop((8, 12, 64, 72)))
    assert torch.equal(actual, expected)
    assert label == 0
    assert [p.name for p in tmp_path.iterdir()] == ['photos.zip']
    dataset.image_sources.close()


def test_damping_caps_74_plus_2_without_changing_source_class_mass():
    rows = [{'split': 'train', 'label': 'rust', 'role': 'field', 'source': 'dates',
             'group': 'large' if i < 74 else 'small'} for i in range(76)]
    old = [1 / 148] * 74 + [1 / 4] * 2
    rows += [{'split': 'train', 'label': 'healthy', 'role': 'baseline', 'source': 'pv',
              'group': 'healthy'} for _ in range(3)]
    old += [.1] * 3
    actual, report = damp_group_weights(rows, old, power=.5, max_ratio=4,
                                       cell_fields=('label', 'role', 'source'))
    assert old[74] / old[0] == pytest.approx(37)
    assert max(actual[:76]) / min(actual[:76]) == pytest.approx(4)
    assert sum(actual[:76]) == pytest.approx(1)
    assert sum(actual[76:]) == pytest.approx(.3)
    assert report['cells'][0]['groups'] == 2


@pytest.mark.parametrize('power,cap', [(-.1, 4), (1.1, 4), (True, 4), (.5, .9), (.5, float('inf'))])
def test_damping_rejects_invalid_method_parameters(power, cap):
    row = {'split': 'train', 'label': 'healthy', 'group': 'one'}
    with pytest.raises(ValueError):
        damp_group_weights([row], [1.], power=power, max_ratio=cap, cell_fields=('label',))


def test_field_selection_does_not_use_pooled_or_pv_score():
    rows = [{'split': 'val', 'source': 'pv', 'role': 'baseline'} for _ in range(4)]
    rows += [{'split': 'val', 'source': 'field', 'role': 'field'} for _ in range(2)]
    report = validation_metrics(rows, np.array([0, 1, 0, 1, 0, 1]),
                                np.array([0, 1, 0, 1, 0, 0]), ['a', 'b'])
    config = {'selection_metric': 'field_macro_f1', 'source_f1_floors': {'pv': .95}}
    assert selection_score(config, report) == pytest.approx(1 / 3)
    assert selection_score(config, report) < report['macro_f1']
    report['per_source']['pv']['macro_f1'] = .94
    assert selection_score(config, report) == -1
    report['per_role']['field']['missing_labels'] = ['b']
    with pytest.raises(ValueError, match='every configured class'):
        selection_score(config, report)


def test_partial_field_protocol_keeps_missing_classes_and_all_output_predictions():
    rows = [{'split': 'val', 'source': 'wild', 'role': 'field'} for _ in range(2)]
    rows += [{'split': 'val', 'source': 'pv', 'role': 'baseline'} for _ in range(3)]
    report = validation_metrics(rows, np.array([0, 1, 0, 1, 2]),
                                np.array([0, 2, 0, 1, 2]), ['a', 'b', 'c'])
    config = {'selection_metric': 'field_supported_macro_f1', 'labels': ['a', 'b', 'c'],
              'selection_field_labels': ['a', 'b'], 'source_f1_floors': {'pv': 1.}}
    assert selection_score(config, report) == pytest.approx(.5)
    assert report['per_role']['field']['missing_labels'] == ['c']
    assert report['per_role']['field']['confusion_matrix'][1][2] == 1
    config['selection_field_labels'] = ['a', 'c']
    with pytest.raises(ValueError, match='predeclared'):
        selection_score(config, report)


@pytest.mark.parametrize('loss', ['ce', 'logitnorm'])
def test_standalone_source_plan_does_not_require_teacher_cache(tmp_path, monkeypatch, loss):
    monkeypatch.chdir(tmp_path)
    rows = [{'path': f'{i}.png', 'label': 'a' if i % 2 == 0 else 'b',
             'group': f'frame-{i}', 'sha256': f'{i + 1:064x}',
             'split': 'train' if i < 2 else 'val'} for i in range(4)]
    def write_csv(path, values):
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    manifest = tmp_path / 'manifest.csv'
    sources = tmp_path / 'sources.csv'
    write_csv(manifest, rows)
    write_csv(sources, [dict(row, source='field', role='field') for row in rows])
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    plan = {'manifest': 'manifest.csv', 'manifest_sha256': digest(manifest),
            'data_root': '.', 'labels': ['a', 'b'], 'counts': {'train': 2, 'val': 2},
            'source_metadata': {'path': 'sources.csv', 'sha256': digest(sources)},
            'selection_metric': 'field_macro_f1'}
    source_plan = tmp_path / 'source-plan.json'
    source_plan.write_text(json.dumps(plan), encoding='utf-8')
    args = SimpleNamespace(source_plan=source_plan, manifest=manifest, data_root=tmp_path,
                           development_only=True, train_loss=loss, class_weight_power=0)
    joined, teachers, actual_plan, kd = distillation_inputs(args, rows, ['a', 'b'])
    assert teachers == [] and kd is None
    assert actual_plan == plan
    assert all(row['role'] == 'field' for row in joined)
