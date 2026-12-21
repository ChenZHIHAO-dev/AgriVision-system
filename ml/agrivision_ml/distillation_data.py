"""Train-only, row-aligned targets from immutable offline teacher predictions.

Cache construction and teacher/model selection require their own reviewed recipe.
This reader never turns validation predictions into student training targets.
"""
from dataclasses import dataclass
import hashlib
import operator
from pathlib import Path

import numpy as np
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class TeacherCache:
    """Only train tensors are retained; batch indices reference manifest rows."""

    logits: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    image_sha256: tuple[str, ...]
    labels: tuple[str, ...]
    path: str
    sha256: str

    @classmethod
    def load(cls, path, metadata, train_rows, labels, *, expected_sha256, manifest_sha256):
        path = Path(path)
        if any(row.get('split') != 'train' for row in train_rows) or not train_rows:
            raise ValueError('Distillation targets accept nonempty train rows only')
        if not labels or len(set(labels)) != len(labels) or tuple(metadata.get('labels', ())) != tuple(labels):
            raise ValueError('Teacher/student class coordinates differ')
        declared = metadata.get('manifest_sha256', metadata.get('data_manifest_sha256'))
        if declared != manifest_sha256:
            raise ValueError('Teacher cache was fitted from a different manifest')
        if ('manifest_sha256' in metadata and 'data_manifest_sha256' in metadata
                and metadata['manifest_sha256'] != metadata['data_manifest_sha256']):
            raise ValueError('Teacher manifest declarations conflict')
        if file_sha256(path) != expected_sha256:
            raise ValueError('Teacher cache file changed')
        required = {'train_x', 'train_logits', 'train_y', 'train_sha256'}
        with np.load(path, allow_pickle=False) as values:
            if not required.issubset(values.files):
                raise ValueError('Teacher cache lacks explicit train-only row identities')
            # Do not materialize other NPZ members, especially val/test arrays.
            features = np.asarray(values['train_x'], dtype=np.float32)
            logits = np.asarray(values['train_logits'], dtype=np.float32)
            truth = np.asarray(values['train_y'])
            hashes = np.asarray(values['train_sha256'])
        count = len(train_rows)
        if (features.ndim != 2 or features.shape[0] != count or features.shape[1] < 1
                or logits.shape != (count, len(labels)) or not np.isfinite(features).all() or not np.isfinite(logits).all()):
            raise ValueError('Teacher logits/features have invalid dimensions or nonfinite values')
        if truth.shape != (count,) or truth.dtype.kind not in 'iu':
            raise ValueError('Teacher targets must be integer class coordinates')
        if hashes.shape != (count,) or hashes.dtype.kind not in 'US':
            raise ValueError('Teacher cache needs one SHA string per train row')
        image_hashes = tuple(hashes.astype('U').tolist())
        expected_hashes = tuple(r['sha256'] for r in train_rows)
        if image_hashes != expected_hashes or len(set(image_hashes)) != count:
            raise ValueError('Teacher cache row order, identity or uniqueness differs from train manifest')
        expected_truth = [labels.index(r['label']) for r in train_rows]
        if not np.array_equal(truth, expected_truth):
            raise ValueError('Teacher targets do not match manifest class coordinates')
        if file_sha256(path) != expected_sha256:
            raise ValueError('Teacher cache changed while loading')
        return cls(torch.from_numpy(np.ascontiguousarray(logits)), torch.from_numpy(np.ascontiguousarray(features)),
                   torch.from_numpy(np.ascontiguousarray(truth.astype(np.int64))),
                   image_hashes, tuple(labels), str(path.resolve()), expected_sha256)

    def batch(self, indices, *, device='cpu'):
        """Repeated sampler draws reuse the same real-photo teacher target."""
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        index = np.asarray(indices)
        if (index.ndim != 1 or index.dtype.kind not in 'iu' or len(index) < 1
                or (index < 0).any() or (index >= len(self.image_sha256)).any()):
            raise ValueError('Teacher batch needs valid integer train-row indices')
        index = torch.from_numpy(index.astype(np.int64, copy=False))
        return {'logits': self.logits[index].to(device), 'features': self.features[index].to(device),
                'targets': self.targets[index].to(device)}


class IndexedTrainingImages(torch.utils.data.Dataset):
    """Preserve source-row indices while the ordinary image dataset augments.

    A weighted sampler may draw a row repeatedly. Its cached clean-photo teacher
    target remains aligned; this is explicitly cross-view distillation.
    """

    def __init__(self, images, teachers):
        if not teachers or any(tuple(images.labels) != t.labels for t in teachers):
            raise ValueError('Student dataset and teacher class coordinates differ')
        hashes = tuple(row['sha256'] for row in images.rows)
        if (any(row.get('split') != 'train' for row in images.rows)
                or any(hashes != teacher.image_sha256 for teacher in teachers)):
            raise ValueError('Student dataset and teacher train-row identities differ')
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError('Student training index out of range')
        image, target = self.images[index]
        return image, target, index
