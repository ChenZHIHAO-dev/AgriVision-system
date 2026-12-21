import copy
import csv
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ml.agrivision_ml import train
from ml.agrivision_ml.adaptation import LoRAQKV, inject_qv_lora, standard_state_dict


def arguments(**values):
    defaults = dict(max_batches=0, precision='fp32', architecture='convnext_tiny', train_loss='ce',
                    accumulation_steps=1, sam_rho=0., grad_clip=100.)
    defaults.update(values)
    return SimpleNamespace(**defaults)


def test_gradient_accumulation_matches_full_weighted_batch_with_short_tail():
    torch.manual_seed(8)
    model = nn.Linear(3, 2)
    reference = copy.deepcopy(model)
    images, labels = torch.randn(3, 3), torch.tensor([0, 1, 0])
    weights = torch.tensor([.5, 2.])
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
    total_loss, mass = train.classification_loss(reference(images), labels, weights)
    (total_loss / mass).backward()
    reference_optimizer.step()
    report = train._advanced_epoch(model, [(images[:2], labels[:2]), (images[2:], labels[2:])],
        optimizer, torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'),
        arguments(accumulation_steps=2), weights, [2, 1], {}, ['a', 'b'])
    assert report['train_images_seen'] == 3
    assert report['loss'] == pytest.approx(float(total_loss.detach() / mass), abs=1e-7)
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, expected)


def test_sam_advanced_epoch_applies_exactly_one_optimizer_update_per_window():
    model = nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    calls = []
    optimizer.register_step_post_hook(lambda *a: calls.append(1))
    inputs, target = torch.randn(5, 3), torch.tensor([0, 1, 0, 1, 0])
    report = train._advanced_epoch(model, [(inputs[:2], target[:2]), (inputs[2:4], target[2:4]),
                                        (inputs[4:], target[4:])], optimizer,
        torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'),
        arguments(accumulation_steps=2, sam_rho=.05), torch.ones(2), [3, 2], {}, ['a', 'b'])
    assert len(calls) == 2
    assert report['train_images_seen'] == 5
    assert sum(report['train_processed_draws_by_class'].values()) == 5


def test_lora_stage_keeps_all_base_parameters_frozen_and_exports_standard_keys():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(4, 12)
            self.head = nn.Linear(4, 2)
    model = Network()
    reference_keys = set(model.state_dict())
    inject_qv_lora(model, rank=2)
    train.configure_adaptation(model, 'dinov2_vitb14_reg4', 'lora', False)
    assert isinstance(model.attn.qkv, LoRAQKV)
    assert model.attn.qkv.base.weight.requires_grad is False
    assert model.attn.qkv.q_down.weight.requires_grad
    assert model.head.weight.requires_grad
    assert set(standard_state_dict(model)) == reference_keys
    assert isinstance(model.attn.qkv, LoRAQKV)  # exporting does not mutate next epoch
    train.configure_adaptation(model, 'dinov2_vitb14_reg4', 'lora', True)
    assert model.attn.qkv.q_down.weight.requires_grad is False
    assert model.head.weight.requires_grad


@pytest.mark.parametrize('loss_name,views', [('supcon', 2), ('logitnorm', 1), ('logit-adjustment', 1)])
def test_advanced_losses_run_real_backward_and_count_originals_once(loss_name, views):
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
            self.head = nn.Linear(4, 2)

        def forward(self, images):
            return self.head(self.encoder(images.mean(dim=(-1, -2))))
    model = Network()
    capture = {}
    model.head.register_forward_pre_hook(lambda _m, values: capture.update(value=values[0]))
    shape = (3, 2, 3, 8, 8) if views == 2 else (3, 3, 8, 8)
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    before = model.encoder[0].weight.detach().clone()
    report = train._advanced_epoch(model, [(torch.randn(shape), torch.tensor([0, 1, 0]))], optimizer,
        torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'), arguments(train_loss=loss_name),
        torch.ones(2), [2, 1], capture, ['a', 'b'])
    assert report['train_images_seen'] == 3
    assert sum(report['train_processed_draws_by_class'].values()) == 3
    assert not torch.equal(before, model.encoder[0].weight)
    assert report['contrastive_microbatch_only'] is (loss_name == 'supcon')
    assert torch.isfinite(torch.tensor(report['loss']))


def test_development_training_does_not_open_final_image_and_keeps_old_default_flags(tmp_path, monkeypatch):
    from PIL import Image
    from ml.agrivision_ml import training_curves

    rows = []
    for i in range(6):
        image_path = tmp_path / f'{i}.png'
        Image.new('RGB', (64, 64), (30 + i * 20, 80, 100)).save(image_path)
        rows.append(dict(path=image_path.name, label=['a', 'b'][i % 2], group=str(i),
                         sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(), split='train' if i < 4 else 'val'))
    rows.append(dict(path='must-not-open-final.jpg', label='a', group='final', sha256='0' * 64, split='test'))
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({'crop': 'radish', 'labels': {'a': 'A', 'b': 'B'}}))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = nn.Sequential(nn.Linear(3, 2))

        def forward(self, images):
            return self.classifier(images.mean(dim=(-1, -2)))
    monkeypatch.setattr(train, 'build_model', lambda *a, **k: Network())
    monkeypatch.setattr(training_curves, 'save_training_curves', lambda *a: None)
    args = train.parser().parse_args(['--data-root', str(tmp_path), '--manifest', str(manifest), '--labels', str(labels),
        '--output', str(tmp_path / 'bundle'), '--architecture', 'convnext_tiny', '--no-pretrained', '--input-size', '64',
        '--batch-size', '2', '--epochs', '1', '--freeze-epochs', '0', '--precision', 'fp32', '--device', 'cpu',
        '--workers', '0', '--development-only'])
    metadata = train.train(args)
    assert metadata['development_only'] is True and metadata['validated'] is False
    assert metadata['validation']['train_images_seen'] == 4
    assert 'adaptation' not in metadata  # default invocation keeps its old metadata contract
