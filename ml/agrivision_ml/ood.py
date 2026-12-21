"""Independent OOD scores. Higher always means more unlike training data.

Feature statistics are fitted on train only; deployment thresholds use val only.
These functions do not certify a dataset's provenance or enable a model for use.
Definitions: Energy (NeurIPS 2020), LogitNorm/KNN (ICML 2022), ViM (CVPR 2022).
"""
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite and positive")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _matrix(value, name, *, columns=None):
    value = np.asarray(value, dtype=np.float64)
    if (value.ndim != 2 or min(value.shape, default=0) < 1
            or not np.isfinite(value).all()):
        raise ValueError(f"{name} must be a nonempty finite matrix")
    if columns is not None and value.shape[1] != columns:
        raise ValueError(f"{name} feature/class dimension mismatch")
    return value


def _logits(value):
    value = _matrix(value, "logits")
    if value.shape[1] < 2:
        raise ValueError("logits need at least two classes")
    return value


def _scores(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
        raise ValueError("scores must be a nonempty finite vector")
    return value


def _logsumexp(value):
    maximum = value.max(axis=1)
    with np.errstate(over="ignore", under="ignore"):
        result = maximum + np.log(np.exp(value - maximum[:, None]).sum(axis=1))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite logsumexp result")
    return result


def logit_norm_loss(logits, targets, *, temperature=0.04, eps=1e-7, reduction="mean"):
    """Cross entropy of L2-normalized logits; inference still uses raw logits."""
    temperature, eps = _positive(temperature, "temperature"), _positive(eps, "eps")
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 2
            or min(logits.shape) < 1 or logits.shape[1] < 2
            or not logits.is_floating_point() or not torch.isfinite(logits).all()):
        raise ValueError("logits must be a nonempty finite floating N x C tensor")
    # Avoid overflow in the norm when this loss is used under mixed precision.
    stable = logits.float() if logits.dtype in {torch.float16, torch.bfloat16} else logits
    norm = torch.linalg.vector_norm(stable, dim=1, keepdim=True)
    if not torch.isfinite(norm).all():
        raise ValueError("Nonfinite logit norm")
    normalized = stable / (norm + eps)
    return F.cross_entropy(normalized / temperature, targets, reduction=reduction)


def msp_score(logits, *, temperature=1.0):
    """1 - maximum softmax probability, for comparison with independent scores."""
    value, temperature = _logits(logits), _positive(temperature, "temperature")
    with np.errstate(over="ignore", under="ignore"):
        relative = (value - value.max(axis=1, keepdims=True)) / temperature
        return -np.expm1(-np.log(np.exp(relative).sum(axis=1)))


def energy_score(logits, *, temperature=1.0):
    """-T log(sum(exp(logits/T))); inputs are raw, unnormalized logits."""
    temperature = _positive(temperature, "temperature")
    value = _logits(logits)
    maximum = value.max(axis=1)
    with np.errstate(over="ignore", under="ignore"):
        relative = (value - maximum[:, None]) / temperature
        result = -maximum - temperature * np.log(np.exp(relative).sum(axis=1))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite energy score")
    return result


def _train_only(split):
    if split != "train":
        raise ValueError("OOD statistics must be fitted on train only")


def _unit(features):
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    if (norm <= 1e-12).any() or not np.isfinite(norm).all():
        raise ValueError("KNN features must have finite nonzero L2 norms")
    return features / norm


class KNNIndex:
    """Exact kth squared distance between unit-normalized classifier features.

    No FAISS dependency is needed for the small CPU deployment bank. Queries
    are chunked; bank size and k are explicit experimental choices.
    """
    def __init__(self, k=50):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = int(k)
        self.features = None

    def fit(self, train_features, *, split="train"):
        _train_only(split)
        features = _unit(_matrix(train_features, "train_features"))
        if len(features) < self.k:
            raise ValueError("k exceeds number of train features")
        self.features = features.copy()
        return self

    def score(self, features, *, chunk_size=128):
        if self.features is None:
            raise ValueError("KNN index is not fitted")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        query = _unit(_matrix(features, "features", columns=self.features.shape[1]))
        result = []
        for start in range(0, len(query), chunk_size):
            distances = np.maximum(0.0, 2.0 - 2.0 * query[start:start + chunk_size] @ self.features.T)
            result.append(np.partition(distances, self.k - 1, axis=1)[:, self.k - 1])
        return np.concatenate(result)

    def save(self, path):
        if self.features is None:
            raise ValueError("KNN index is not fitted")
        # Refuse to overwrite the statistics of another experiment.
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, method="knn", version=1, fit_split="train",
                                features=self.features, k=self.k)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as state:
            _check_state(state, "knn")
            k = state["k"].item()
            instance = cls(k).fit(state["features"], split=state["fit_split"].item())
        return instance


def _check_state(state, method):
    if (state["method"].item() != method or state["version"].item() != 1
            or state["fit_split"].item() != "train"):
        raise ValueError("Invalid OOD index method/version/fit split")


class ViMScorer:
    """Virtual logit minus logsumexp, using an affine final classifier.

    Features must be exactly the inputs of that final Linear layer, before
    any KNN normalization. Principal dimension is chosen before evaluation.
    """
    def __init__(self, principal_dim):
        if (isinstance(principal_dim, bool) or not isinstance(principal_dim, (int, np.integer))
                or principal_dim < 1):
            raise ValueError("principal_dim must be a positive integer")
        self.principal_dim = int(principal_dim)
        self.origin = self.residual_basis = self.alpha = self.num_classes = None

    def fit(self, train_features, weight, bias, *, split="train"):
        _train_only(split)
        features = _matrix(train_features, "train_features")
        weight = _matrix(weight, "weight", columns=features.shape[1])
        bias = np.asarray(bias, dtype=np.float64)
        if (weight.shape[0] < 2 or bias.shape != (weight.shape[0],)
                or not np.isfinite(bias).all()):
            raise ValueError("Invalid classifier bias/classes")
        dimension = features.shape[1]
        if not self.principal_dim < min(dimension, len(features)):
            raise ValueError("principal_dim needs a nonempty residual space and more train rows")
        origin = -np.linalg.pinv(weight) @ bias
        shifted = features - origin
        # Uncentered second moment around the classifier origin, as in ViM.
        _, eigenvectors = np.linalg.eigh(shifted.T @ shifted / len(features))
        residual = eigenvectors[:, :dimension - self.principal_dim]
        residual_norm = np.linalg.norm(shifted @ residual, axis=1).mean()
        numerator = (features @ weight.T + bias).max(axis=1).mean()
        if residual_norm <= 1e-12 or numerator <= 0:
            raise ValueError("Degenerate ViM training residual or nonpositive logit scale")
        alpha = numerator / residual_norm
        if not np.isfinite(alpha):
            raise ValueError("Nonfinite ViM scale")
        self.origin, self.residual_basis, self.alpha = origin, residual, float(alpha)
        self.num_classes = weight.shape[0]
        return self

    def score(self, features, logits):
        if self.origin is None:
            raise ValueError("ViM scorer is not fitted")
        features = _matrix(features, "features", columns=len(self.origin))
        logits = _logits(logits)
        if logits.shape != (len(features), self.num_classes):
            raise ValueError("ViM logits do not match feature rows/class count")
        residual = np.linalg.norm((features - self.origin) @ self.residual_basis, axis=1)
        score = self.alpha * residual - _logsumexp(logits)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite ViM score")
        return score

    def save(self, path):
        if self.origin is None:
            raise ValueError("ViM scorer is not fitted")
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, method="vim", version=1, fit_split="train",
                                principal_dim=self.principal_dim, origin=self.origin,
                                residual_basis=self.residual_basis, alpha=self.alpha,
                                num_classes=self.num_classes)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as state:
            _check_state(state, "vim")
            instance = cls(state["principal_dim"].item())
            origin = np.asarray(state["origin"], dtype=np.float64)
            if origin.ndim != 1 or not len(origin) or not np.isfinite(origin).all():
                raise ValueError("Invalid ViM origin")
            residual = _matrix(state["residual_basis"], "residual_basis")
            if residual.shape != (len(origin), len(origin) - instance.principal_dim):
                raise ValueError("Invalid ViM residual dimensions")
            if not np.allclose(residual.T @ residual, np.eye(residual.shape[1]), atol=1e-6):
                raise ValueError("Invalid ViM residual basis")
            classes = state["num_classes"].item()
            if isinstance(classes, bool) or not isinstance(classes, int) or classes < 2:
                raise ValueError("Invalid ViM classes")
            instance.origin, instance.residual_basis = origin, residual
            instance.alpha = _positive(state["alpha"].item(), "alpha")
            instance.num_classes = classes
        return instance


def calibrate_threshold(known_val_scores, *, coverage=0.95, split="val"):
    """Empirical known acceptance >= coverage; ties are accepted (score <= t).

    This is a coverage operating point, not a guarantee of accepted accuracy
    or of the unknown false-accept rate. Do not fit it on test observations.
    """
    if split != "val":
        raise ValueError("OOD threshold calibration requires val only")
    if not np.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    scores = _scores(known_val_scores)
    return float(np.sort(scores)[ceil(coverage * len(scores)) - 1])


def evaluate_ood(known_scores, unknown_scores, *, threshold=None, target_tpr=0.95):
    """AUROC and unknown acceptance at >= target ID acceptance (FPR95).

    ID is the positive class; high OOD scores are negated for its ROC.
    The evaluation operating point is descriptive, never a deployable fitted
    threshold. Fixed-threshold FAR/coverage are reported only when supplied.
    """
    known, unknown = _scores(known_scores), _scores(unknown_scores)
    combined = np.concatenate((known, unknown))
    is_id = np.arange(len(combined)) < len(known)
    order = np.argsort(combined, kind="stable")
    # End each group of ties together so AUROC awards ties half credit.
    ends = np.r_[np.flatnonzero(np.diff(combined[order])), len(order) - 1]
    true_positive = np.r_[0, np.cumsum(is_id[order])[ends]] / len(known)
    false_positive = np.r_[0, np.cumsum(~is_id[order])[ends]] / len(unknown)
    auroc = float(np.trapezoid(true_positive, false_positive))
    evaluation_threshold = calibrate_threshold(known, coverage=target_tpr)
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    return {
        "auroc": auroc, "positive_class": "in_distribution",
        "score_direction": "higher_is_unknown", "id_count": len(known), "unknown_count": len(unknown),
        "target_id_tpr": target_tpr, "achieved_id_tpr": float(np.mean(known <= evaluation_threshold)),
        "fpr_at_target_tpr": float(np.mean(unknown <= evaluation_threshold)),
        "evaluation_threshold": evaluation_threshold,
        "deployment_threshold": None if threshold is None else float(threshold),
        "unknown_false_accept_rate": None if threshold is None else float(np.mean(unknown <= threshold)),
        "known_coverage": None if threshold is None else float(np.mean(known <= threshold)),
        "low_sample_warning": min(len(known), len(unknown)) < 20,
    }
