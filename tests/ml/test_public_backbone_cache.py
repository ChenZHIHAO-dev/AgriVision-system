"""Raw feature extraction adapters use synthetic ZIP bytes and CPU tensors."""
import csv
import hashlib
from io import BytesIO
import json
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from ml.agrivision_ml import linear_probe
from ml.agrivision_ml.model import preprocessing
from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader
from scripts import cache_public_backbone as worker


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def test_default_encode_factory_preserves_old_arguments_and_raw_output(monkeypatch, tmp_path):
    calls = []
    def previous(*args, **kwargs):
        calls.append((args, kwargs))
        return [(torch.tensor([2., 3., 4.]), 0)]
    monkeypatch.setattr(linear_probe, 'Images', previous)
    rows = [{'label': 'crop'}]
    x, y = linear_probe.encode(nn.Identity(), tmp_path, rows, ['crop'], 224, batch_size=8)
    np.testing.assert_array_equal(x, [[2., 3., 4.]])
    np.testing.assert_array_equal(y, [0])
    assert calls == [((tmp_path, rows, ['crop'], 224, False), {'resize': 'letterbox', 'augmentation': 'light'})]


def test_explicit_factory_reads_member_sha_and_roi_without_resolving_virtual_os_path(tmp_path, monkeypatch):
    pixels = np.zeros((12, 20, 3), dtype=np.uint8);pixels[:, :10, 0] = 255;pixels[:, 10:, 1] = 255
    output = BytesIO();Image.fromarray(pixels).save(output, 'PNG');content = output.getvalue()
    member = 'images/leaf-one.png'
    with zipfile.ZipFile(tmp_path/'source.zip', 'w') as archive:
        archive.writestr(member, content)
    row = {'path': 'virtual::never-an-existing-file', 'archive': 'source.zip', 'member': member,
           'crop_box': json.dumps([0, 0, 10, 12]), 'label': 'crop', 'sha256': hashlib.sha256(content).hexdigest()}
    monkeypatch.setattr(linear_probe, 'Images', lambda *_a, **_k: pytest.fail('Old OS-path adapter was used'))
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    with ImageSourceReader(tmp_path) as reader:
        dataset = worker.SourceImages(reader, [row], ['crop'], preprocessing(224, resize='letterbox'))
        x, y = linear_probe.encode(model, tmp_path, [row], ['crop'], 224,
                                   dataset_factory=lambda *_a, **_k: dataset)
    expected = preprocessing(224, resize='letterbox')(Image.fromarray(pixels[:, :10]))
    np.testing.assert_allclose(x[0], expected.mean((-1, -2)).numpy(), atol=1e-6)
    assert y.tolist() == [0]
    row['sha256'] = '0'*64
    with ImageSourceReader(tmp_path) as reader, pytest.raises(ValueError, match='SHA256'):
        worker.SourceImages(reader, [row], ['crop'], preprocessing(224))[0]


def test_manifest_join_preserves_member_roi_and_rejects_final_or_cross_role_identity(tmp_path):
    (tmp_path/'archive.zip').write_bytes(b'metadata-only-not-opened')
    rows = [{'path': 'virtual::'+str(i), 'archive': 'archive.zip', 'member': 'source/'+str(i)+'.png',
             'crop_box': '', 'label': ['a', 'b'][i % 2], 'group': str(i), 'sha256': f'{i:064x}',
             'split': 'train' if i < 2 else 'val'} for i in range(4)]
    sources = [dict(row, source='synthetic', role='baseline', physical_component='physical-'+str(i)) for i, row in enumerate(rows)]
    write_csv(tmp_path/'manifest.csv', rows);write_csv(tmp_path/'sources.csv', sources)
    config = {'manifest': 'manifest.csv', 'sources': 'sources.csv', 'labels': ['a', 'b'],
              'counts': {'train': 2, 'val': 2}, 'archives': {'archive.zip': 'a'*64}}
    assert worker.rows_for_config(tmp_path, config) == rows
    sources[3]['crop_box'] = '[0,0,2,2]';write_csv(tmp_path/'sources.csv', sources)
    with pytest.raises(ValueError, match='join every original member/ROI'):
        worker.rows_for_config(tmp_path, config)
    sources[3]['crop_box'] = '';sources[3]['physical_component'] = 'physical-0'
    write_csv(tmp_path/'sources.csv', sources)
    with pytest.raises(ValueError, match='cross public feature roles'):
        worker.rows_for_config(tmp_path, config)
