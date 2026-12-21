import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ml.agrivision_ml.adaptation import (
    FeatureDistillation,
    LoRAQKV,
    assert_fusion_compatible,
    average_state_dicts,
    inject_qv_lora,
    logit_adjustment_loss,
    merge_lora,
    response_distillation_loss,
    sam_perturbation,
    supervised_contrastive_loss,
)


def test_lora_zero_initialization_and_merged_output_match_unwrapped_linear():
    torch.manual_seed(3)
    base = nn.Linear(8, 24)
    reference = copy.deepcopy(base)
    adapter = LoRAQKV(base, rank=2, alpha=4.)
    x = torch.randn(2, 5, 8)
    assert torch.equal(adapter(x), reference(x))
    adapter(x).square().mean().backward()
    assert base.weight.grad is None and base.bias.grad is None
    with torch.no_grad():
        adapter.q_up.weight.add_(torch.randn_like(adapter.q_up.weight) * .1)
        adapter.v_up.weight.add_(torch.randn_like(adapter.v_up.weight) * .1)
    output = adapter(x)
    merged = adapter.merged_linear()
    torch.testing.assert_close(merged(x), output, atol=3e-7, rtol=2e-6)
    # K is never adapted.
    assert torch.equal(merged.weight[8:16], reference.weight[8:16])


def test_lora_name_injection_requires_match_and_restores_standard_state_keys():
    model = nn.Module()
    model.attn = nn.Module()
    model.attn.qkv = nn.Linear(4, 12)
    model.head = nn.Linear(4, 2)
    standard_keys = list(model.state_dict())
    assert inject_qv_lora(model, rank=2) == ['attn.qkv']
    assert model.head.weight.requires_grad is False
    assert model.attn.qkv.q_up.weight.requires_grad is True
    merge_lora(model)
    assert list(model.state_dict()) == standard_keys
    with pytest.raises(ValueError, match='No compatible'):
        inject_qv_lora(nn.Linear(4, 8))


@pytest.mark.parametrize('rank,alpha', [(0, 8), (9, 8), (True, 8), (2, float('nan'))])
def test_lora_invalid_configuration(rank, alpha):
    with pytest.raises(ValueError):
        LoRAQKV(nn.Linear(8, 24), rank=rank, alpha=alpha)


def test_supcon_matches_pairwise_definition_and_is_view_permutation_invariant():
    features = torch.tensor([[[1., 0.], [.9, .1]], [[0., 1.], [.1, .9]]], requires_grad=True)
    labels = torch.tensor([0, 1])
    loss = supervised_contrastive_loss(features, labels, temperature=.2)
    x = F.normalize(features.reshape(4, 2), dim=-1)
    similarities = x @ x.T / .2
    manual = []
    for i in range(4):
        other = [j for j in range(4) if j != i]
        positive = i ^ 1
        manual.append(-(similarities[i, positive] - torch.logsumexp(similarities[i, other], dim=0)))
    torch.testing.assert_close(loss, torch.stack(manual).mean())
    torch.testing.assert_close(loss, supervised_contrastive_loss(features.flip(1), labels, temperature=.2))
    loss.backward()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0


def test_supcon_rejects_missing_second_real_view_and_nonfinite_input():
    with pytest.raises(ValueError, match='V>=2'):
        supervised_contrastive_loss(torch.randn(2, 1, 4), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match='finite'):
        supervised_contrastive_loss(torch.full((2, 2, 4), float('nan')), torch.tensor([0, 1]))


def test_logit_adjustment_uniform_draw_priors_equal_ce_and_counts_are_train_only():
    logits = torch.tensor([[.8, -.2], [.1, .4]], requires_grad=True)
    labels = torch.tensor([0, 1])
    adjusted = logit_adjustment_loss(logits, labels, [50, 50])
    torch.testing.assert_close(adjusted, F.cross_entropy(logits, labels))
    natural = logit_adjustment_loss(logits, labels, [9, 1], tau=.5)
    expected = F.cross_entropy(logits + .5 * torch.tensor([.9, .1]).log(), labels)
    torch.testing.assert_close(natural, expected)
    with pytest.raises(ValueError, match='Positive finite'):
        logit_adjustment_loss(logits, labels, [10, 0])


def test_sam_uses_global_gradient_norm_restores_weights_and_keeps_second_gradients():
    p = nn.Parameter(torch.tensor([1., 2.]))
    (p.square().sum()).backward()
    original = p.detach().clone()
    gradient = p.grad.clone()
    with sam_perturbation([p], rho=.2):
        torch.testing.assert_close(p, original + .2 * gradient / gradient.norm())
        p.grad = None
        p.square().sum().backward()
        second_gradient = p.grad.clone()
    assert torch.equal(p, original)
    assert torch.equal(p.grad, second_gradient)
    assert not torch.equal(p.grad, gradient)


def test_sam_failure_restores_every_parameter():
    model = nn.Linear(2, 2)
    state = copy.deepcopy(model.state_dict())
    model(torch.ones(2, 2)).sum().backward()
    with pytest.raises(RuntimeError, match='second pass'):
        with sam_perturbation(model.parameters()):
            raise RuntimeError('second pass failed')
    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key])


def test_weight_averaging_is_convex_keeps_integer_buffers_and_rejects_incompatible_states():
    a = {'w': torch.tensor([1., 3.]), 'counter': torch.tensor(2)}
    b = {'w': torch.tensor([5., 7.]), 'counter': torch.tensor(2)}
    averaged = average_state_dicts([a, b], [.75, .25])
    assert torch.equal(averaged['w'], torch.tensor([2., 4.]))
    assert averaged['counter'].dtype == torch.int64 and averaged['counter'] == 2
    with pytest.raises(ValueError, match='buffers differ'):
        average_state_dicts([a, {**b, 'counter': torch.tensor(3)}])
    with pytest.raises(ValueError, match='sum to one'):
        average_state_dicts([a, b], [.8, .4])
    with pytest.raises(ValueError, match='nonfinite'):
        average_state_dicts([a, {**b, 'w': torch.tensor([float('nan'), 7.])}])


def test_weight_fusion_rejects_label_permutation_even_for_same_shape_head():
    metadata = {'architecture': 'convnext_tiny', 'labels': ['a', 'b'],
                'input_size': 224, 'resize': 'letterbox', 'normalization': 'imagenet'}
    assert_fusion_compatible([metadata, dict(metadata)])
    with pytest.raises(ValueError, match='label coordinates'):
        assert_fusion_compatible([metadata, {**metadata, 'labels': ['b', 'a']}])


def test_teacher_ensemble_kd_uses_probabilities_detaches_teachers_and_has_student_gradients():
    student = torch.tensor([[1., .5], [-.5, .4]], requires_grad=True)
    teachers = [torch.tensor([[.5, 2.], [-1., 3.]], requires_grad=True),
                torch.tensor([[3., 1.], [2., -.2]], requires_grad=True)]
    temperature = 2.
    target = torch.stack([F.softmax(t.detach() / temperature, dim=-1) for t in teachers]).mean(0)
    expected = F.kl_div(F.log_softmax(student / temperature, dim=-1), target, reduction='batchmean') * temperature ** 2
    loss = response_distillation_loss(student, teachers, temperature=temperature)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert student.grad.abs().sum() > 0
    assert all(t.grad is None for t in teachers)


def test_feature_kd_handles_different_teacher_widths_with_train_only_projections():
    torch.manual_seed(5)
    objective = FeatureDistillation(4, [6, 8])
    student = torch.randn(3, 4, requires_grad=True)
    teachers = [torch.randn(3, 6, requires_grad=True), torch.randn(3, 8, requires_grad=True)]
    loss = objective(student, teachers)
    loss.backward()
    assert student.grad.abs().sum() > 0
    assert all(p.grad is not None for p in objective.parameters())
    assert all(t.grad is None for t in teachers)
    assert torch.isfinite(loss)
