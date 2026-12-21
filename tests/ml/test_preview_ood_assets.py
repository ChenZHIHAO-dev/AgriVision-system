"""A preview must carry the exact validated OOD assets, never just a flag."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import inference, internal_preview as preview
from ml.agrivision_ml.ood import KNNIndex


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(3, 2)

    def forward(self, pixels):
        return self.head(pixels.mean((-1, -2)))


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    torch.save(TinyVision().state_dict(), source / 'weights.pt')
    index = source / 'ood/index.npz'
    index.parent.mkdir()
    KNNIndex(1).fit(np.eye(3)).save(index)
    metadata = dict(task='crop_identification', labels=['maize', 'radish'],
        label_names={'maize': 'Maize', 'radish': 'Radish'},
        architecture='dinov2_vitb14_reg4', input_size=64, resize='letterbox',
        version='synthetic', development_only=True, validated=False, threshold=.7, margin=.12,
        ood=dict(method='knn', index_file='ood/index.npz', index_sha256=preview.digest(index),
                 model_weights_sha256=preview.digest(source / 'weights.pt'),
                 feature_layer='head', threshold=.2, calibration_split='val', temperature=1.))
    (source / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    monkeypatch.setattr(inference, 'build_model', lambda *_args, **_kwargs: TinyVision())
    return source, metadata


def report_for(source, metadata, tmp_path):
    identity = dict(source_weights_sha256=preview.digest(source / 'weights.pt'),
                    source_metadata_sha256=preview.digest(source / 'metadata.json'),
                    source_development_only=True)
    report = dict(preview.metrics([[19, 1], [1, 19]]), labels=metadata['labels'], source_identity=identity)
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(report), encoding='utf-8')
    return report, path


def test_preview_copies_pinned_index_and_loads_real_ood_without_changing_source(candidate, tmp_path):
    source, metadata = candidate
    report, path = report_for(source, metadata, tmp_path)
    originals = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()}
    output = tmp_path / 'preview'
    emitted = preview.export_preview(source, output, report, path)
    assert emitted['ood'] == metadata['ood']
    assert (output / 'ood/index.npz').read_bytes() == (source / 'ood/index.npz').read_bytes()
    assert emitted['preview_release']['ood_files_sha256'] == {'ood/index.npz': metadata['ood']['index_sha256']}
    assert emitted['development_ready'] is True
    assert emitted['validated'] is emitted['field_verified'] is False
    predictor = inference.Predictor(output, 'cpu')
    image = BytesIO()
    Image.new('RGB', (80, 64), 'red').save(image, 'PNG')
    result = predictor.predict_with_ood(image)
    assert result['ood']['method'] == 'knn' and result['ood']['status'] == 'calibrated'
    assert {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob('*') if p.is_file()} == originals


@pytest.mark.parametrize('problem', ['missing', 'changed', 'weights', 'escape', 'absolute', 'reserved'])
def test_preview_rejects_invalid_index_before_creating_a_release(candidate, tmp_path, problem):
    source, metadata = candidate
    if problem == 'missing':
        (source / 'ood/index.npz').unlink()
    elif problem == 'changed':
        (source / 'ood/index.npz').write_bytes(b'changed')
    elif problem == 'weights':
        metadata['ood']['model_weights_sha256'] = '0' * 64
    elif problem == 'escape':
        metadata['ood']['index_file'] = '../escape.npz'
    elif problem == 'absolute':
        metadata['ood']['index_file'] = str((source / 'ood/index.npz').resolve())
    else:
        metadata['ood']['index_file'] = './metadata.json'
    (source / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    report, path = report_for(source, metadata, tmp_path)
    output = tmp_path / 'declined'
    with pytest.raises(ValueError, match='Preview OOD'):
        preview.export_preview(source, output, report, path)
    assert not output.exists()


def test_incomplete_index_copy_cannot_publish_ready_metadata(candidate, tmp_path, monkeypatch):
    source, metadata = candidate
    report, path = report_for(source, metadata, tmp_path)
    original_copy = preview.shutil.copy2

    def broken_copy(original, target):
        if Path(original).name == 'index.npz':
            Path(target).write_bytes(b'incomplete')
            return target
        return original_copy(original, target)

    monkeypatch.setattr(preview.shutil, 'copy2', broken_copy)
    output = tmp_path / 'partial'
    with pytest.raises(ValueError, match='changed during export'):
        preview.export_preview(source, output, report, path)
    assert output.is_dir() and not (output / 'metadata.json').exists()
