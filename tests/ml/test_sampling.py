"""用合成清单验证采样质量、损失权重及真实训练接线，不读取项目图片。"""
from collections import Counter
import csv
import hashlib
import json

from PIL import Image
import pytest
import torch
from torch import nn
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from ml.agrivision_ml import train as training
from ml.agrivision_ml.sampling import sampling_plan


def rows():
    return [{'label': label, 'group': group, 'split': 'train'}
            for label, group in [('a', 'leaf1')] * 3 + [('a', 'leaf2'), ('b', 'leaf3')]]


@pytest.mark.parametrize('mode', ['class', 'class-group'])
def test_balanced_class_mass_and_real_support(mode):
    records = rows()
    weights, plan = sampling_plan(records, ['a', 'b'], mode)
    mass = Counter()
    for row, weight in zip(records, weights):
        mass[row['label']] += weight
    assert mass['a'] == pytest.approx(mass['b'])
    assert plan['expected_class_probability'] == pytest.approx({'a': .5, 'b': .5})
    assert plan['class_loss_weights'] == {'a': 1., 'b': 1.}
    assert plan['class_support']['a'] == {'images': 4, 'declared_groups': 2, 'images_without_group': 0}
    assert plan['draws_per_epoch'] == 5 and plan['replacement']
    assert records == rows()  # no relabeling, splitting, or duplicate rows
    if mode == 'class-group':
        assert sum(weights[:3]) == pytest.approx(weights[3])


def test_shuffle_preserves_loss_default_and_explicit_override():
    weights, plan = sampling_plan(rows(), ['a', 'b'])
    assert weights == [1.] * 5
    assert not plan['replacement'] and plan['class_weight_power'] == 1.
    assert plan['expected_class_probability'] == {'a': .8, 'b': .2}
    assert plan['class_loss_weights'] == {'a': .625, 'b': 2.5}
    _, combined = sampling_plan(rows(), ['a', 'b'], 'class', 1.)
    assert combined['class_loss_weights'] == plan['class_loss_weights']
    _, uniform = sampling_plan(rows(), ['a', 'b'], 'shuffle', 0.)
    assert uniform['class_loss_weights'] == {'a': 1., 'b': 1.}


def test_seeded_replacement_repeats_images_and_advances_each_epoch():
    weights, _ = sampling_plan(rows(), ['a', 'b'], 'class-group')
    left = WeightedRandomSampler(weights, 100, generator=torch.Generator().manual_seed(42))
    right = WeightedRandomSampler(weights, 100, generator=torch.Generator().manual_seed(42))
    first = list(left)
    assert first == list(right)
    second = list(left)
    assert second == list(right) and second != first
    assert len(set(first)) <= 5 < len(first)


@pytest.mark.parametrize('power', [-1., float('nan'), float('inf')])
def test_invalid_loss_power(power):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        sampling_plan(rows(), ['a', 'b'], class_weight_power=power)


def test_invalid_manifest_support():
    records = rows()
    with pytest.raises(ValueError, match='Every class'):
        sampling_plan(records, ['a', 'b', 'c'])
    with pytest.raises(ValueError, match='unknown labels'):
        sampling_plan(records, ['a'])
    records[0]['split'] = 'val'
    with pytest.raises(ValueError, match='train rows only'):
        sampling_plan(records, ['a', 'b'])
    records = rows()
    records[0]['group'] = ' '
    with pytest.raises(ValueError, match='nonempty group'):
        sampling_plan(records, ['a', 'b'], 'class-group')
    _, plan = sampling_plan(records, ['a', 'b'], 'class')
    assert plan['class_support']['a']['images_without_group'] == 1


@pytest.mark.parametrize('mode,power', [('shuffle', 1.), ('class', 0.), ('class-group', 0.)])
def test_training_wiring_and_draw_receipts(tmp_path, monkeypatch, mode, power):
    records = rows() + [{'label': label, 'group': 'val-' + label, 'split': 'val'} for label in ['a', 'b']]
    for index, row in enumerate(records):
        path = tmp_path / f'{index}.png'
        Image.new('RGB', (64, 64), (50 + index, 90, 100)).save(path)
        row.update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({'crop': 'synthetic', 'labels': {'a': 'A', 'b': 'B'}}))

    class TinyNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.classifier = nn.Linear(3, 2)

        def forward(self, images):
            return self.classifier(self.pool(images))

    loaders = []
    original_loader = training.DataLoader

    def capture_loader(*args, **kwargs):
        loader = original_loader(*args, **kwargs)
        loaders.append(loader)
        return loader

    monkeypatch.setattr(training, 'DataLoader', capture_loader)
    monkeypatch.setattr(training, 'build_model', lambda *args, **kwargs: TinyNetwork())
    output = tmp_path / 'bundle'
    args = training.parser().parse_args([
        '--data-root', str(tmp_path), '--manifest', str(manifest), '--labels', str(labels),
        '--output', str(output), '--no-pretrained', '--device', 'cpu', '--workers', '0',
        '--input-size', '64', '--batch-size', '2', '--epochs', '1', '--sampling', mode,
    ])
    metadata = training.train(args)
    plan = metadata['sampling']
    assert plan['class_weight_power'] == power
    assert (isinstance(loaders[0].sampler, WeightedRandomSampler)) == (mode != 'shuffle')
    assert isinstance(loaders[1].sampler, SequentialSampler)
    assert not any(row['split'] != 'train' for row in loaders[0].dataset.rows)
    assert not any(row['split'] != 'val' for row in loaders[1].dataset.rows)
    assert plan['class_support']['a']['images'] == 4
    assert plan['class_support']['a']['declared_groups'] == 2
    history = json.loads((output / 'training.json').read_text())
    epoch = history[0]
    assert sum(epoch['train_draws_by_class'].values()) == 5
    assert sum(epoch['train_processed_draws_by_class'].values()) == epoch['train_images_seen'] == 5
    assert epoch['counts'] == [1, 1]  # validation kept original distribution
    with pytest.raises(FileExistsError, match='new or empty'):
        training.train(args)


def test_nonempty_output_rejected_before_reading_inputs(tmp_path):
    output = tmp_path / 'bundle'
    output.mkdir()
    sentinel = output / 'weights.pt'
    sentinel.write_bytes(b'keep original')
    args = training.parser().parse_args([
        '--data-root', str(tmp_path), '--manifest', 'nonexistent.csv', '--labels', 'nonexistent.json',
        '--output', str(output),
    ])
    with pytest.raises(FileExistsError, match='new or empty'):
        training.train(args)
    assert sentinel.read_bytes() == b'keep original'
