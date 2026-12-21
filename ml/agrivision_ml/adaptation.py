"""Small shared adaptation primitives; recipes and dataset policy stay explicit.

LoRA: https://github.com/microsoft/LoRA
SupCon: https://arxiv.org/abs/2004.11362
SAM optimizer: https://arxiv.org/abs/2010.01412
WiSE-FT: https://arxiv.org/abs/2109.01903
Model soups: https://arxiv.org/abs/2203.05482
"""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRAQKV(nn.Module):
    """Separate low-rank Q and V updates on a fused QKV linear projection.

    The pretrained QKV matrix and bias remain frozen. Merge before exporting a
    normal registered architecture; no LoRA wrapper is needed during inference.
    """

    def __init__(self, linear, rank=4, alpha=8.):
        super().__init__()
        if not isinstance(linear, nn.Linear) or linear.out_features != 3 * linear.in_features:
            raise ValueError('LoRAQKV requires a fused square Q/K/V linear projection')
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= linear.in_features:
            raise ValueError('LoRA rank must be a positive integer no larger than hidden size')
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('LoRA alpha must be finite and positive')
        self.base = linear.requires_grad_(False)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.scale = alpha / rank
        factory = {'device': linear.weight.device, 'dtype': linear.weight.dtype}
        self.q_down = nn.Linear(linear.in_features, rank, bias=False, **factory)
        self.q_up = nn.Linear(rank, linear.in_features, bias=False, **factory)
        self.v_down = nn.Linear(linear.in_features, rank, bias=False, **factory)
        self.v_up = nn.Linear(rank, linear.in_features, bias=False, **factory)
        nn.init.zeros_(self.q_up.weight)
        nn.init.zeros_(self.v_up.weight)

    def forward(self, x):
        q, k, v = self.base(x).chunk(3, dim=-1)
        q = q + self.scale * self.q_up(self.q_down(x))
        v = v + self.scale * self.v_up(self.v_down(x))
        return torch.cat((q, k, v), dim=-1)

    @torch.no_grad()
    def merged_linear(self):
        merged = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None,
                           device=self.base.weight.device, dtype=self.base.weight.dtype)
        merged.weight.copy_(self.base.weight)
        hidden = self.in_features
        merged.weight[:hidden].add_(self.q_up.weight @ self.q_down.weight, alpha=self.scale)
        merged.weight[2 * hidden:].add_(self.v_up.weight @ self.v_down.weight, alpha=self.scale)
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_qv_lora(model, *, rank=4, alpha=8., suffix='attn.qkv'):
    """Freeze first, then inject only named fused projections; caller enables head.

    No name match is an error: silently training only the head is not LoRA.
    """
    targets = [(name, module) for name, module in model.named_modules() if name.endswith(suffix)]
    if not targets or any(not isinstance(module, nn.Linear) for _, module in targets):
        raise ValueError('No compatible unwrapped QKV projections found')
    model.requires_grad_(False)
    for name, module in targets:
        parent_name, _, child = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRAQKV(module, rank, alpha))
    return [name for name, _ in targets]


def merge_lora(model):
    """Replace all Q/V adapters in place with normal nn.Linear modules."""
    targets = [(name, module) for name, module in model.named_modules() if isinstance(module, LoRAQKV)]
    if not targets:
        raise ValueError('No LoRA adapter to merge')
    for name, module in targets:
        parent_name, _, child = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, module.merged_linear())
    return [name for name, _ in targets]


def standard_state_dict(model):
    """Merged export without altering adapters used by the next training epoch."""
    state = dict(model.state_dict())
    for name, module in model.named_modules():
        if isinstance(module, LoRAQKV):
            prefix = name + '.'
            for key in list(state):
                if key.startswith(prefix):
                    del state[key]
            merged = module.merged_linear()
            state[prefix + 'weight'] = merged.weight.detach()
            if merged.bias is not None:
                state[prefix + 'bias'] = merged.bias.detach()
    return state


def supervised_contrastive_loss(features, targets, *, temperature=.1):
    """SupCon over N x V x D, V>=2 online views; all views act as anchors.

    The caller must supply the two real augmented views and document tiny batch
    limitations. Self-pairs are excluded; no validation features become negatives.
    """
    if (features.ndim != 3 or features.shape[0] < 1 or features.shape[1] < 2 or features.shape[2] < 1
            or features.shape[0] != targets.numel()):
        raise ValueError('SupCon needs N x V x D features, V>=2, and N labels')
    if not math.isfinite(temperature) or temperature <= 0 or not torch.isfinite(features).all():
        raise ValueError('SupCon requires finite features and positive temperature')
    samples, views, width = features.shape
    vectors = F.normalize(features.float(), dim=-1).reshape(samples * views, width)
    labels = targets.to(features.device).reshape(-1).repeat_interleave(views)
    off_diagonal = ~torch.eye(len(vectors), dtype=torch.bool, device=vectors.device)
    positives = labels[:, None].eq(labels[None, :]) & off_diagonal
    logits = vectors @ vectors.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(logits.masked_fill(~off_diagonal, -torch.inf), dim=1, keepdim=True)
    positive_log_prob = log_prob.masked_fill(~positives, 0.).sum(dim=1)
    return -(positive_log_prob / positives.sum(dim=1)).mean()


def logit_adjustment_loss(logits, targets, train_counts, *, tau=1., reduction='mean'):
    """Training-time CE(z + tau*log(pi)); pi must match the train draw policy.

    Class/group-balanced sampling already makes draw priors uniform. Do not pass
    natural-image counts for that sampler and call it the same long-tail method.
    """
    if logits.ndim != 2 or not torch.isfinite(logits).all():
        raise ValueError('Finite N x C logits required')
    counts = torch.as_tensor(train_counts, device=logits.device, dtype=torch.float32)
    if counts.ndim != 1 or len(counts) != logits.shape[1] or not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('Positive finite train-only counts for every class required')
    if not math.isfinite(tau) or tau < 0:
        raise ValueError('Logit adjustment tau must be finite and nonnegative')
    log_prior = (counts / counts.sum()).log()
    return F.cross_entropy(logits.float() + tau * log_prior, targets, reduction=reduction)


@contextmanager
def sam_perturbation(parameters, *, rho=.05):
    """Perturb using first-pass gradients; restore even if second pass fails.

    Caller zeroes gradients within the context, backpropagates a second time,
    exits (restoring weights), then updates once with the base optimizer. Use
    BF16/FP32; FP16 GradScaler requires separate explicit two-pass handling.
    """
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError('SAM rho must be finite and positive')
    parameters = [p for p in parameters if p.requires_grad and p.grad is not None]
    if not parameters:
        raise ValueError('SAM requires first-pass gradients')
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        raise ValueError('SAM first-pass gradients must be finite')
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in parameters]))
    scale = float(rho / (norm + 1e-12))
    originals = []
    try:
        with torch.no_grad():
            for parameter in parameters:
                originals.append((parameter, parameter.detach().clone()))
                parameter.add_(parameter.grad, alpha=scale)
        yield
    finally:
        with torch.no_grad():
            for parameter, original in originals:
                parameter.copy_(original)


def assert_fusion_compatible(metadata):
    """Require identical model coordinates, head labels and inference transform."""
    if len(metadata) < 2:
        raise ValueError('Fusion requires at least two model identities')
    required = ('architecture', 'labels', 'input_size', 'resize', 'normalization')
    reference = metadata[0]
    if any(k not in reference for k in required):
        raise ValueError('Incomplete fusion identity')
    for candidate in metadata[1:]:
        if any(candidate.get(k) != reference[k] for k in required):
            raise ValueError('Cannot fuse different architectures, label coordinates or transforms')


def average_state_dicts(states, coefficients=None):
    """Convex weight average for compatible checkpoints, without inference cost.

    Model coordinates must be checked separately with assert_fusion_compatible.
    Integer buffers must agree exactly; they are never rounded from an average.
    """
    if len(states) < 2:
        raise ValueError('At least two states required')
    weights = [1. / len(states)] * len(states) if coefficients is None else list(coefficients)
    if (len(weights) != len(states) or any(not math.isfinite(w) or w < 0 for w in weights)
            or not math.isclose(sum(weights), 1., abs_tol=1e-8)):
        raise ValueError('Fusion coefficients must be finite, nonnegative and sum to one')
    keys = states[0].keys()
    if any(state.keys() != keys for state in states[1:]):
        raise ValueError('Checkpoint keys differ')
    averaged = {}
    for key in keys:
        tensors = [state[key].detach().cpu() for state in states]
        first = tensors[0]
        if any(t.shape != first.shape or t.dtype != first.dtype for t in tensors[1:]):
            raise ValueError('Checkpoint tensor shape or dtype differs: ' + key)
        if torch.is_floating_point(first):
            if any(not torch.isfinite(t).all() for t in tensors):
                raise ValueError('Checkpoint contains nonfinite values: ' + key)
            value = torch.zeros_like(first, dtype=torch.float64)
            for weight, tensor in zip(weights, tensors):
                value.add_(tensor.to(torch.float64), alpha=weight)
            averaged[key] = value.to(first.dtype)
        else:
            if any(not torch.equal(first, tensor) for tensor in tensors[1:]):
                raise ValueError('Nonfloating checkpoint buffers differ: ' + key)
            averaged[key] = first.clone()
    return averaged


class FeatureDistillation(nn.Module):
    """Train-only student projections into each frozen teacher feature space."""

    def __init__(self, student_dim, teacher_dims):
        super().__init__()
        if student_dim < 1 or not teacher_dims or any(dim < 1 for dim in teacher_dims):
            raise ValueError('Positive student and teacher feature dimensions required')
        self.projections = nn.ModuleList(nn.Linear(student_dim, dim, bias=False) for dim in teacher_dims)

    def forward(self, student_features, teacher_features):
        if len(teacher_features) != len(self.projections):
            raise ValueError('Teacher feature count differs from projections')
        losses = []
        for projection, target in zip(self.projections, teacher_features):
            if student_features.ndim != 2 or target.ndim != 2 or len(student_features) != len(target):
                raise ValueError('Aligned N x D teacher/student feature batches required')
            if not torch.isfinite(student_features).all() or not torch.isfinite(target).all():
                raise ValueError('Nonfinite feature distillation input')
            projected = F.normalize(projection(student_features.float()), dim=-1)
            target = F.normalize(target.detach().float(), dim=-1)
            losses.append((projected - target).square().sum(dim=-1).mean())
        return torch.stack(losses).mean()


def response_distillation_loss(student_logits, teacher_logits, *, temperature=4.):
    """KL of mean frozen teacher probabilities, multiplied by T squared."""
    if not teacher_logits or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Frozen teachers and positive finite distillation temperature required')
    if any(t.shape != student_logits.shape for t in teacher_logits):
        raise ValueError('Teacher/student class labels and batch coordinates must match')
    if not torch.isfinite(student_logits).all() or any(not torch.isfinite(t).all() for t in teacher_logits):
        raise ValueError('Nonfinite distillation logits')
    target = torch.stack([F.softmax(t.detach().float() / temperature, dim=-1) for t in teacher_logits]).mean(0)
    return F.kl_div(F.log_softmax(student_logits.float() / temperature, dim=-1), target,
                    reduction='batchmean') * temperature ** 2
