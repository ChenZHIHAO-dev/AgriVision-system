import hashlib

import numpy as np
import pytest
import torch

from ml.agrivision_ml.distillation_data import IndexedTrainingImages, TeacherCache, file_sha256


@pytest.fixture
def cache(tmp_path):
    rows = [dict(split='train', label=label, sha256=hashlib.sha256(str(i).encode()).hexdigest())
            for i, label in enumerate(['a', 'b', 'a'])]
    labels = ['a', 'b']
    metadata = {'labels': labels, 'manifest_sha256': 'frozen-manifest'}
    path = tmp_path / 'predictions.npz'
    np.savez_compressed(path, train_x=np.arange(12).reshape(3, 4), train_logits=np.arange(6).reshape(3, 2),
                        train_y=[0, 1, 0], train_sha256=[r['sha256'] for r in rows],
                        val_x=np.full((2, 4), np.nan), val_y=[1, 0], test_logits=np.full((1, 2), np.nan))
    return path, metadata, rows, labels


def load(cache, **changes):
    path, metadata, rows, labels = cache
    options = {'expected_sha256': file_sha256(path), 'manifest_sha256': 'frozen-manifest', **changes}
    return TeacherCache.load(path, metadata, rows, labels, **options)


def test_reader_never_materializes_validation_or_test_targets(cache, monkeypatch):
    from ml.agrivision_ml import distillation_data as module
    original = module.np.load
    touched = []

    class TrainOnly:
        def __init__(self, value): self.value, self.files = value, value.files
        def __enter__(self): return self
        def __exit__(self, *args): self.value.close()
        def __getitem__(self, key):
            assert key.startswith('train_')
            touched.append(key)
            return self.value[key]
    monkeypatch.setattr(module.np, 'load', lambda *a, **kw: TrainOnly(original(*a, **kw)))
    teacher = load(cache)
    assert set(touched) == {'train_x', 'train_logits', 'train_y', 'train_sha256'}
    batch = teacher.batch(torch.tensor([2, 0, 2]))
    torch.testing.assert_close(batch['logits'], torch.tensor([[4., 5.], [0., 1.], [4., 5.]]))


def test_cache_cannot_silently_reorder_equal_class_rows(cache):
    path, metadata, rows, labels = cache
    rows[0], rows[2] = rows[2], rows[0]
    with pytest.raises(ValueError, match='row order'):
        TeacherCache.load(path, metadata, rows, labels, expected_sha256=file_sha256(path), manifest_sha256='frozen-manifest')


def test_validation_rows_class_permutations_and_file_changes_are_rejected(cache):
    path, metadata, rows, labels = cache
    with pytest.raises(ValueError, match='class coordinates'):
        TeacherCache.load(path, metadata, rows, labels[::-1], expected_sha256=file_sha256(path), manifest_sha256='frozen-manifest')
    with pytest.raises(ValueError, match='different manifest'):
        load(cache, manifest_sha256='other-manifest')
    with pytest.raises(ValueError, match='file changed'):
        load(cache, expected_sha256='0' * 64)
    rows[0]['split'] = 'val'
    with pytest.raises(ValueError, match='train rows only'):
        load(cache)


@pytest.mark.parametrize('indices', [[-.5], [-1], [3], [True], [], [[0]]])
def test_teacher_indexing_never_coerces_invalid_sampler_coordinates(cache, indices):
    with pytest.raises(ValueError, match='integer train-row indices'):
        load(cache).batch(indices)


def test_indexed_images_preserve_sampler_draw_alignment_and_reject_reordered_source(cache):
    _, _, rows, labels = cache
    teacher = load(cache)

    class Images:
        def __init__(self): self.rows, self.labels = list(rows), labels
        def __len__(self): return len(self.rows)
        def __getitem__(self, index): return torch.tensor([index]), labels.index(self.rows[index]['label'])

    images = Images()
    indexed = IndexedTrainingImages(images, [teacher])
    draws = [indexed[index] for index in [2, 1, 2]]
    assert [item[2] for item in draws] == [2, 1, 2]
    assert [item[1] for item in draws] == [0, 1, 0]
    with pytest.raises(IndexError): indexed[-1]
    images.rows = images.rows[::-1]
    with pytest.raises(ValueError, match='train-row identities'):
        IndexedTrainingImages(images, [teacher])
