import pytest
import torch
from torch.nn import functional as F

from ml.agrivision_ml.distillation import DistillationObjective
from ml.agrivision_ml.distillation_data import TeacherCache


def teacher(width=6, *, order=('a', 'b', 'c'), labels=('healthy', 'spot')):
    return TeacherCache(logits=torch.randn(3, 2, requires_grad=True), features=torch.randn(3, width, requires_grad=True),
        targets=torch.tensor([0, 1, 0]), image_sha256=order, labels=labels, path='synthetic-only', sha256='0' * 64)


def test_response_and_feature_kd_have_student_and_projection_gradients_but_no_teacher_gradients():
    teachers = [teacher(6), teacher(8)]
    objective = DistillationObjective(4, teachers)
    logits, features = torch.randn(3, 2, requires_grad=True), torch.randn(3, 4, requires_grad=True)
    loss, mass, parts = objective(logits, features, torch.tensor([0, 1, 0]), torch.tensor([0, 1, 2]))
    (loss / mass).backward()
    assert mass == 3 and parts['student_views'] == 1
    assert logits.grad.abs().sum() > 0 and features.grad.abs().sum() > 0
    assert all(p.grad is not None for p in objective.parameters())
    assert all(t.logits.grad is None and t.features.grad is None for t in teachers)
    assert all(not key.startswith('teachers') for key in objective.state_dict())


def test_two_view_mass_counts_originals_and_matches_plain_ce_control():
    objective = DistillationObjective(4, [teacher()], ce_weight=1., response_weight=0., feature_weight=0.)
    logits, features = torch.randn(6, 2), torch.randn(6, 4)
    target = torch.tensor([0, 1, 0])
    loss, mass, parts = objective(logits, features, target, [0, 1, 2])
    torch.testing.assert_close(loss / mass, F.cross_entropy(logits, target.repeat_interleave(2)))
    assert mass == 3 and parts['student_views'] == 2


def test_repeated_sampler_draws_keep_corresponding_clean_teacher_targets():
    objective = DistillationObjective(4, [teacher()])
    loss, mass, _ = objective(torch.randn(3, 2), torch.randn(3, 4), torch.tensor([0, 0, 1]), [2, 2, 1])
    assert mass == 3 and torch.isfinite(loss)
    with pytest.raises(ValueError, match='row indices'):
        objective(torch.randn(3, 2), torch.randn(3, 4), torch.tensor([0, 1, 0]), [2, 2, 1])


def test_teachers_cannot_mix_class_permutations_or_different_image_orders():
    with pytest.raises(ValueError, match='coordinates'):
        DistillationObjective(4, [teacher(), teacher(order=('c', 'a', 'b'))])
    with pytest.raises(ValueError, match='coordinates'):
        DistillationObjective(4, [teacher(), teacher(labels=('spot', 'healthy'))])


@pytest.mark.parametrize('kwargs', [{'temperature': 0.}, {'feature_weight': -.1}, {'ce_weight': 0., 'response_weight': 0.},
                                  {'ce_weight': float('nan')}, {'label_smoothing': 1.}])
def test_invalid_distillation_objectives_fail_closed(kwargs):
    with pytest.raises(ValueError):
        DistillationObjective(4, [teacher()], **kwargs)
