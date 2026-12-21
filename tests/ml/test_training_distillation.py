import copy
import csv
import json
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import train, training_curves
from ml.agrivision_ml.distillation import DistillationObjective
from ml.agrivision_ml.distillation_data import TeacherCache, file_sha256


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 4)
        self.classifier = nn.Sequential(nn.Linear(4, 2))

    def forward(self, images):
        values = images.mean(dim=(-1, -2)) if images.ndim == 4 else images
        return self.classifier(self.encoder(values))


def test_kd_accumulation_and_clipping_match_one_batch_including_projections():
    torch.manual_seed(71)
    model = Network()
    teachers = [TeacherCache(torch.randn(3, 2, requires_grad=True), torch.randn(3, width, requires_grad=True),
        torch.tensor([0, 1, 0]), ('a', 'b', 'c'), ('healthy', 'spot'), 'synthetic', 'f'*64) for width in (6, 8)]
    objective = DistillationObjective(4, teachers)
    reference, reference_objective = copy.deepcopy(model), copy.deepcopy(objective)
    captured, reference_captured = {}, {}
    model.classifier[0].register_forward_pre_hook(lambda _m, values: captured.update(value=values[0]))
    reference.classifier[0].register_forward_pre_hook(lambda _m, values: reference_captured.update(value=values[0]))
    inputs, targets = torch.randn(3, 3), torch.tensor([0, 1, 0])
    actual_parameters = list(model.parameters()) + list(objective.parameters())
    expected_parameters = list(reference.parameters()) + list(reference_objective.parameters())
    optimizer = torch.optim.SGD(actual_parameters, lr=.1)
    reference_optimizer = torch.optim.SGD(expected_parameters, lr=.1)
    initial_projection = [p.detach().clone() for p in objective.parameters()]
    logits = reference(inputs)
    loss, mass, _ = reference_objective(logits, reference_captured['value'], targets, [0, 1, 2])
    (loss / mass).backward()
    torch.nn.utils.clip_grad_norm_(expected_parameters, .1)
    reference_optimizer.step()
    args = SimpleNamespace(max_batches=0, precision='fp32', architecture='convnext_tiny', train_loss='ce',
        accumulation_steps=2, sam_rho=0., grad_clip=.1)
    report = train._advanced_epoch(model,
        [(inputs[:2], targets[:2], torch.tensor([0, 1])), (inputs[2:], targets[2:], torch.tensor([2]))],
        optimizer, torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'), args,
        torch.ones(2), [2, 1], captured, ['healthy', 'spot'], objective)
    assert report['train_images_seen'] == 3
    assert report['loss'] == pytest.approx(float(loss.detach() / mass), abs=1e-6)
    assert report['max_gradient_norm'] > .1
    for actual, expected in zip(actual_parameters, expected_parameters):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)
    assert any(not torch.equal(before, after) for before, after in zip(initial_projection, objective.parameters()))
    assert all(t.features.grad is None and t.logits.grad is None for t in teachers)
    assert all(value > 0 for value in report['distillation_losses'].values())


def student_inputs(tmp_path, monkeypatch, *, source_plan=False):
    rows = []
    count = 8 if source_plan else 6
    for index in range(count):
        path = tmp_path / f'{index}.png'
        Image.new('RGB', (64, 64), (20+index*20, 120, 90)).save(path)
        rows.append(dict(path=path.name, label=['a', 'b'][index % 2], group=str(index),
            sha256=file_sha256(path), split='train' if index < 4 else 'val'))
    if not source_plan:
        rows.append(dict(path='final-must-not-be-read.png', label='a', group='final', sha256='0'*64, split='test'))
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({'crop': 'maize', 'labels': {'a': 'A', 'b': 'B'}}))
    metadata = tmp_path / 'teacher.json'
    metadata.write_text(json.dumps({'manifest_sha256': file_sha256(manifest), 'labels': ['a', 'b']}))
    predictions = tmp_path / 'targets.npz'
    np.savez_compressed(predictions, train_x=np.arange(24, dtype=np.float32).reshape(4, 6),
        train_logits=np.array([[2., -1.], [-1., 2.], [2., -1.], [-1., 2.]], dtype=np.float32),
        train_y=np.array([0, 1, 0, 1]), train_sha256=[r['sha256'] for r in rows[:4]],
        val_x=np.full((2, 6), np.nan), test_logits=np.full((1, 2), np.nan))
    recipe = {'schema_version': 1, 'manifest_sha256': file_sha256(manifest), 'teachers': [
        {'path': str(predictions), 'sha256': file_sha256(predictions),
         'metadata': str(metadata), 'metadata_sha256': file_sha256(metadata)}]}
    if source_plan:
        monkeypatch.chdir(tmp_path)
        sources = tmp_path / 'sources.csv'
        source_rows = [dict(row, source='pv' if i % 4 < 2 else 'field',
                           role='baseline' if i % 4 < 2 else 'field') for i, row in enumerate(rows)]
        with sources.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=source_rows[0].keys())
            writer.writeheader(); writer.writerows(source_rows)
        plan = tmp_path / 'source-plan.json'
        plan.write_text(json.dumps({'manifest': str(manifest), 'manifest_sha256': file_sha256(manifest),
            'data_root': str(tmp_path), 'labels': ['a', 'b'], 'counts': {'train': 4, 'val': 4},
            'source_metadata': {'path': str(sources), 'sha256': file_sha256(sources)},
            'sampling': 'class-role-group', 'selection_metric': 'mean_source_macro_f1',
            'selection_sources': ['pv', 'field']}))
        recipe['source_plan'] = {'path': str(plan), 'sha256': file_sha256(plan)}
        monkeypatch.setattr(subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='synthetic-source-test'))
    recipe_path = tmp_path / 'distillation.json'
    recipe_path.write_text(json.dumps(recipe))
    monkeypatch.setattr(train, 'build_model', lambda *a, **k: Network())
    monkeypatch.setattr(training_curves, 'save_training_curves', lambda *a: None)
    args = train.parser().parse_args(['--data-root', str(tmp_path), '--manifest', str(manifest),
        '--labels', str(labels), '--output', str(tmp_path/'bundle'), '--architecture', 'convnext_tiny',
        '--no-pretrained', '--device', 'cpu', '--threads', '2', '--workers', '0', '--epochs', '1',
        '--freeze-epochs', '0', '--input-size', '64', '--batch-size', '2', '--sampling', 'class-group',
        '--precision', 'fp32', '--development-only', '--distillation', str(recipe_path)])
    return args


def test_shared_trainer_exports_only_standard_student_weights_and_preserves_final(tmp_path, monkeypatch):
    args = student_inputs(tmp_path, monkeypatch)
    metadata = train.train(args)
    state = torch.load(args.output/'weights.pt', weights_only=True)
    assert set(state) == set(Network().state_dict())
    assert metadata['development_only'] is True and metadata['validated'] is False
    assert metadata['validation']['train_images_seen'] == 4
    assert metadata['validation']['optimizer_updates'] == 2
    assert metadata['distillation']['cache_role'] == 'train_only'
    projection = metadata['distillation']['training_projections']
    assert projection['deployed'] is False
    assert projection['sha256'] == file_sha256(args.output/projection['path'])
    assert metadata['optimizer']['initial_lr_by_group']['distillation_projections'] == args.lr


def test_source_balancing_is_real_replacement_sampling_and_validation_stays_per_source(tmp_path, monkeypatch):
    args = student_inputs(tmp_path, monkeypatch, source_plan=True)
    metadata = train.train(args)
    sampling = metadata['sampling']
    assert sampling['replacement'] is True and sampling['draws_per_epoch'] == 4
    assert sampling['expected_role_probability'] == pytest.approx({'baseline': .5, 'field': .5})
    assert set(metadata['validation']['per_source']) == {'pv', 'field'}
    assert metadata['validation']['selection_score'] == pytest.approx(
        sum(r['macro_f1'] for r in metadata['validation']['per_source'].values()) / 2)


def test_kd_requires_explicit_development_mode_before_reading_teacher_targets(tmp_path, monkeypatch):
    args = student_inputs(tmp_path, monkeypatch)
    args.development_only = False
    with pytest.raises(ValueError, match='development-only'):
        train.train(args)
