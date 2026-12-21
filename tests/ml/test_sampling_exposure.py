"""曝光上限采样规则及其在共享训练器中的接线；只用合成清单和小网络，不需要显卡。"""
from collections import Counter
import csv
import hashlib
import json
import math

from PIL import Image
import pytest
import torch
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from ml.agrivision_ml import train as training
from ml.agrivision_ml.sampling import ExposureSampler, sampling_plan


CAPS = {'power': .5, 'max_ratio': 4, 'max_image_draws_per_epoch': 2, 'max_group_draws_per_epoch': 4}


def rows():
    """两个类别：a 有两个来源，b 只有一个来源一张图片。"""
    return [{'label': label, 'source': source, 'group': group, 'split': 'train'}
            for label, source, group in [('a', 's1', 'g1'), ('a', 's1', 'g2'), ('a', 's1', 'g2'),
                                         ('a', 's2', 'h1'), ('b', 's1', 'x1')]]


def plan(records, labels=('a', 'b'), **changes):
    return sampling_plan(records, list(labels), 'class-group', class_weight_power=0.,
                         exposure={**CAPS, **changes})


# 改动之前在同一份合成清单上得到的输出；不传 exposure 时必须逐项相同。
@pytest.mark.parametrize('mode,power,weights,loss,probability,replacement', [
    ('shuffle', None, [1.] * 5, {'a': .625, 'b': 2.5}, {'a': .8, 'b': .2}, False),
    ('class', None, [.25, .25, .25, .25, 1.], {'a': 1., 'b': 1.}, {'a': .5, 'b': .5}, True),
    ('class-group', None, [1 / 6] * 3 + [.5, 1.], {'a': 1., 'b': 1.}, {'a': .5, 'b': .5}, True),
    ('class-group', 1.5, [1 / 6] * 3 + [.5, 1.], {'a': .49410588440130926, 'b': 3.952847075210474},
     {'a': .5, 'b': .5}, True),
])
def test_recipes_without_exposure_keep_previous_behaviour(mode, power, weights, loss, probability, replacement):
    records = [{'label': label, 'group': group, 'split': 'train'}
               for label, group in [('a', 'leaf1')] * 3 + [('a', 'leaf2'), ('b', 'leaf3')]]
    actual, described = sampling_plan(records, ['a', 'b'], mode, power)
    assert actual == pytest.approx(weights)
    assert described['class_loss_weights'] == pytest.approx(loss)
    assert described['expected_class_probability'] == pytest.approx(probability)
    assert described['replacement'] is replacement and described['draws_per_epoch'] == 5
    assert 'exposure' not in described and 'sampler' not in described
    assert described['class_support']['a'] == {'images': 4, 'declared_groups': 2, 'images_without_group': 0}


def test_sources_share_the_class_budget_by_independent_groups_without_floor():
    weights, described = plan(rows())
    exposure = described['exposure']
    assert exposure['class_budget'] == {'a': 3, 'b': 2} and described['draws_per_epoch'] == 5
    # a 有三个独立组：s1 两个，s2 一个，所以 s1 拿到 a 预算的三分之二。
    by_source = {cell['source']: cell for cell in exposure['cells'] if cell['label'] == 'a'}
    assert by_source['s1']['effective_groups'] == 2 and by_source['s2']['effective_groups'] == 1
    assert by_source['s1']['budget_draws'] == pytest.approx(2.) and by_source['s2']['budget_draws'] == pytest.approx(1.)
    assert sum(weights[:3]) == pytest.approx(2.) and weights[3] == pytest.approx(1.)
    assert exposure['reduced_draws'] == {'a': 0., 'b': 0.}
    # 极小来源没有保底：把它的组数分给更多来源后，s2 的份额按比例缩小。
    records = rows() + [{'label': 'a', 'source': 's1', 'group': f'extra{index}', 'split': 'train'} for index in range(6)]
    _, wider = plan(records)
    cells = {cell['source']: cell for cell in wider['exposure']['cells'] if cell['label'] == 'a'}
    assert cells['s2']['budget_draws'] == pytest.approx(6 / 9)


def test_class_with_a_single_image_in_one_source_is_reduced_and_recorded():
    weights, described = plan(rows())
    b = next(cell for cell in described['exposure']['cells'] if cell['label'] == 'b')
    assert b['images'] == 1 and b['effective_groups'] == 1
    assert b['max_draws_per_epoch'] == 2 and b['allocated_draws'] == pytest.approx(2.)
    # 预算 2 次恰好等于单图上限，不需要少抽；把上限降到 1 后少抽 1 次并记录。
    assert described['exposure']['reduced_draws']['b'] == 0.
    capped, described = plan(rows(), max_image_draws_per_epoch=1, max_group_draws_per_epoch=1)
    assert capped[4] == pytest.approx(1.) and described['exposure']['reduced_draws'] == {'a': 0., 'b': 1.}
    assert described['draws_per_epoch'] == 4
    assert described['expected_class_probability'] == pytest.approx({'a': .75, 'b': .25})


def test_class_without_any_usable_source_is_rejected():
    with pytest.raises(ValueError, match='Every class needs training images'):
        plan(rows(), labels=('a', 'b', 'c'))
    records = rows()
    del records[0]['source']
    with pytest.raises(ValueError, match='explicit source on every train row'):
        plan(records)


def test_draws_above_group_cap_move_to_other_groups_then_are_dropped():
    # a 的两个来源各一个组，每组的份额相同；组上限压低后，多出的抽取分给同类另一个组。
    records = [{'label': 'a', 'source': source, 'group': source, 'split': 'train'}
               for source in ('s1', 's1', 's2')]
    weights, described = plan(records + [{'label': 'b', 'source': 's1', 'group': 'b', 'split': 'train'}],
                              max_image_draws_per_epoch=1, max_group_draws_per_epoch=1)
    assert sum(weights[:2]) == pytest.approx(1.) and weights[2] == pytest.approx(1.)
    # 每个类别的预算是 2；a 的两个组合计只能抽 2 次，b 的一张图片也只能抽 1 次。
    assert described['exposure']['reduced_draws'] == {'a': 0., 'b': 1.}
    # 两个组都到上限后，再多的预算无处可分，只能少抽。
    starved, starved_plan = plan(records, labels=('a',), max_image_draws_per_epoch=1, max_group_draws_per_epoch=1)
    assert sum(starved) == pytest.approx(2.) and starved_plan['exposure']['reduced_draws'] == {'a': 1.}
    assert [cell['max_draws_per_epoch'] for cell in starved_plan['exposure']['cells']] == [1, 1]


def test_a_group_with_several_classes_is_capped_within_each_class():
    # 田间采集批次组可以同时含有两个类别；每个类别在自己的预算内使用这个组，上限分别计算。
    records = [{'label': 'a', 'source': 'field', 'group': 'session', 'split': 'train'}] * 3
    records += [{'label': 'b', 'source': 'field', 'group': 'session', 'split': 'train'}] * 3
    weights, described = plan(records, max_group_draws_per_epoch=2)
    cells = {(cell['label'], cell['source']): cell for cell in described['exposure']['cells']}
    assert cells['a', 'field']['effective_groups'] == cells['b', 'field']['effective_groups'] == 1
    assert sum(weights[:3]) == pytest.approx(2.) and sum(weights[3:]) == pytest.approx(2.)
    draws = list(ExposureSampler(weights, records, max_image_draws=2, max_group_draws=2, seed=7))
    by_class = Counter((records[index]['label']) for index in draws)
    assert by_class == {'a': 2, 'b': 2} and len(draws) == described['draws_per_epoch']


@pytest.mark.parametrize('changes', [
    {'max_image_draws_per_epoch': 0}, {'max_image_draws_per_epoch': 1.5},
    {'max_image_draws_per_epoch': True}, {'max_group_draws_per_epoch': 1},
])
def test_invalid_caps_are_rejected(changes):
    with pytest.raises(ValueError, match='integer per-epoch draws'):
        plan(rows(), **changes)


def test_exposure_needs_class_group_sampling_and_uniform_loss():
    with pytest.raises(ValueError, match='class-group sampling and uniform class loss'):
        sampling_plan(rows(), ['a', 'b'], 'class', class_weight_power=0., exposure=CAPS)
    with pytest.raises(ValueError, match='class-group sampling and uniform class loss'):
        sampling_plan(rows(), ['a', 'b'], 'class-group', class_weight_power=1., exposure=CAPS)
    with pytest.raises(ValueError, match='exactly these fields'):
        sampling_plan(rows(), ['a', 'b'], 'class-group', class_weight_power=0., exposure={'power': .5})


def test_seeded_sampler_repeats_draws_and_never_exceeds_caps():
    records = [{'label': 'a', 'source': 's1', 'group': f'g{index // 3}', 'split': 'train'} for index in range(30)]
    records += [{'label': 'b', 'source': 's2', 'group': 'only', 'split': 'train'}] * 2
    weights, described = plan(records)
    options = {'max_image_draws': 2, 'max_group_draws': 4}
    left = ExposureSampler(weights, records, seed=42, **options)
    right = ExposureSampler(weights, records, seed=42, **options)
    assert len(left) == described['draws_per_epoch'] == 20
    for _ in range(3):
        first, second = list(left), list(right)
        assert first == second
        counts = Counter(first)
        groups = Counter((records[index]['label'], records[index]['group']) for index in first)
        assert max(counts.values()) <= 2 and max(groups.values()) <= 4
        # b 只有一个两张图片的组，每轮最多抽 4 次，其余 12 次预算少抽并记录。
        assert Counter(records[index]['label'] for index in first) == {'a': 16, 'b': 4}
    assert sum(counts.values()) == len(left)
    assert list(ExposureSampler(weights, records, seed=43, **options)) != first
    with pytest.raises(ValueError, match='exceed the configured caps'):
        ExposureSampler(weights, records, seed=42, max_image_draws=2, max_group_draws=1)


def test_written_plan_has_no_nonfinite_values():
    _, described = plan(rows())
    json.dumps(described, allow_nan=False)
    assert all(math.isfinite(value) for value in described['exposure']['reduced_draws'].values())


def test_training_uses_capped_sampler_and_reports_sources(tmp_path, monkeypatch):
    records = rows() + [{'label': label, 'source': 'val', 'group': 'val-' + label, 'split': 'val'}
                        for label in ('a', 'b')]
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
    exposure = tmp_path / 'exposure.json'
    exposure.write_text(json.dumps(CAPS))

    class TinyNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
            self.classifier = torch.nn.Linear(3, 2)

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
    arguments = ['--data-root', str(tmp_path), '--manifest', str(manifest), '--labels', str(labels),
                 '--output', str(tmp_path / 'bundle'), '--no-pretrained', '--device', 'cpu', '--workers', '0',
                 '--input-size', '64', '--batch-size', '2', '--epochs', '1', '--accumulation-steps', '2',
                 '--sampling', 'class-group', '--class-weight-power', '0']
    training.train(training.parser().parse_args(arguments))
    plain = json.loads((tmp_path / 'bundle/metadata.json').read_text())
    assert isinstance(loaders[0].sampler, WeightedRandomSampler) and 'per_source' not in plain['validation']

    metadata = training.train(training.parser().parse_args(
        arguments + ['--output', str(tmp_path / 'capped'), '--sampling-exposure', str(exposure),
                     '--validation-sources']))
    assert isinstance(loaders[-2].sampler, ExposureSampler) and isinstance(loaders[-1].sampler, SequentialSampler)
    assert all(row['split'] == 'train' for row in loaders[-2].dataset.rows)
    assert metadata['sampling']['sampler'] == 'capped-exposure'
    assert metadata['sampling']['exposure']['max_image_draws_per_epoch'] == 2
    assert set(metadata['validation']['per_source']) == {'val'}
    history = json.loads((tmp_path / 'capped/training.json').read_text())
    assert sum(history[0]['train_draws_by_class'].values()) == metadata['sampling']['draws_per_epoch'] == 5


def test_training_input_is_generated_from_the_original_at_the_requested_size(tmp_path):
    # 448×252 的原图直接按请求的边长补边，不经过任何像素缓存。
    original = tmp_path / 'original.png'
    Image.new('RGB', (448, 252), (70, 120, 90)).save(original)
    row = {'path': original.name, 'label': 'a', 'group': 'g', 'sha256': hashlib.sha256(original.read_bytes()).hexdigest()}
    tensor, target = training.Images(tmp_path, [row], ['a', 'b'], 384, resize='letterbox')[0]
    assert tensor.shape == (3, 384, 384) and target == 0
