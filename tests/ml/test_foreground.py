"""Foreground transformations must keep RGB identity and expose failed masks."""
import numpy as np
from PIL import Image
import pytest

from ml.agrivision_ml.foreground import composite, normalized_input, saliency_mask


def test_black_input_is_finite_and_fixed():
    tensor = normalized_input(Image.new('RGB', (120, 450)))
    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float32 and tensor.flags.c_contiguous and np.isfinite(tensor).all()


@pytest.mark.parametrize('output', [np.ones((1, 1, 320, 320)), np.full((1, 1, 320, 320), np.nan),
                                   np.zeros((320, 320)), np.ones((1, 2, 320, 320))])
def test_invalid_saliency_is_not_silently_an_empty_mask(output):
    with pytest.raises(ValueError):
        saliency_mask(output)


def test_soft_mask_and_neutral_background_preserve_original():
    image = Image.new('RGB', (480, 240), (5, 190, 40))
    before = image.tobytes()
    clear = composite(image, Image.new('L', (320, 320), 255))
    hidden = composite(image, Image.new('L', (320, 320), 0))
    assert clear.tobytes() == before == image.tobytes()
    assert hidden.getpixel((200, 100)) == (124, 116, 104)
    values = np.linspace(2, 5, 320 * 320).reshape(1, 1, 320, 320)
    mask = saliency_mask(values)
    assert mask.mode == 'L' and mask.size == (320, 320)
    assert mask.getextrema() == (0, 255)


def test_unreviewed_mask_geometry_is_rejected():
    with pytest.raises(ValueError):
        composite(Image.new('RGB', (200, 200)), Image.new('L', (200, 200)))


@pytest.mark.parametrize('change', [None, 'image', 'reviewer_source'])
@pytest.mark.parametrize('reviewer, configured', [('independent_gpt_6_1_sol', None), ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'), ('independent_gemini_neon', 'independent_gpt_6_1_sol,independent_gemini_neon')])
def test_reviewed_cache_keeps_all_rows_and_refuses_changed_originals(tmp_path, monkeypatch, change, reviewer, configured):
    from ml.agrivision_ml import review
    if configured is None:
        monkeypatch.delenv(review.REVIEWER_IDS_ENV, raising=False)
    else:
        monkeypatch.setenv(review.REVIEWER_IDS_ENV, configured)
    import csv
    import json
    import sys
    import zipfile
    from ml.agrivision_ml import foreground_cache as cache
    from scripts import audit_training_overlap

    rows = []
    for index, (split, label) in enumerate((s, k) for s in ('train', 'val') for k in ('a', 'b')):
        path = tmp_path / f'{index}.png'
        Image.new('RGB', (40, 30), (index * 30 + 10, 100, 80)).save(path)
        rows.append({'path': path.name, 'label': label, 'group': f'{split}-{label}',
                     'sha256': cache.sha(path), 'split': split})
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for relative in cache.CODE:
        source = tmp_path / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'synthetic source identity')
    (tmp_path / 'artifacts').mkdir()
    with zipfile.ZipFile(tmp_path / 'artifacts/history.zip', 'w'):
        pass
    weights = tmp_path / 'weights.onnx'
    weights.write_bytes(b'synthetic graph is replaced by a stub, never executed')
    config = {'data_root': '.', 'manifest': 'manifest.csv', 'manifest_sha256': cache.sha(manifest),
              'labels': ['a', 'b'], 'counts': {'train': 2, 'val': 2},
              'weights': weights.name, 'weights_sha256': cache.sha(weights), 'audit_inputs': {},
              'reuse_indexes': [], 'cache': '.cache/foreground/synthetic',
              'output': 'artifacts/experiments/mask-cache', 'process_receipt': 'docs/local/process.json',
              'resources': {'wall_seconds': 60, 'max_rss_bytes': 1000000}}
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config), encoding='utf-8')
    monkeypatch.setattr(cache, 'version', lambda _name: 'synthetic')

    class SyntheticMask:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, _image):
            return Image.new('L', (320, 320), 127), {'foreground_fraction_at_half': 0.}

    monkeypatch.setattr(cache, 'SaliencyForeground', SyntheticMask)
    monkeypatch.setattr(audit_training_overlap, 'peak_resident_bytes', lambda: 100)
    approval = {'reviewer': reviewer, 'approved': True,
                'identity': cache.identity(tmp_path, config_path, config)}
    approval_path = tmp_path / 'approval.json'
    approval_path.write_text(json.dumps(approval), encoding='utf-8')
    if change == 'image':
        (tmp_path / rows[0]['path']).write_bytes(b'changed after approval')
    elif change == 'reviewer_source':
        # The approval named the old reviewer logic; the execution identity no longer matches it.
        (tmp_path / 'ml/agrivision_ml/review.py').write_bytes(b'reviewer logic changed after approval')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['foreground_cache', '--config', str(config_path),
                                      '--execute', '--approval', str(approval_path)])
    if change == 'image':
        with pytest.raises(ValueError, match='source bytes changed'):
            cache.main()
        assert not (tmp_path / config['output'] / 'masks.json').exists()
    elif change == 'reviewer_source':
        with pytest.raises(PermissionError, match='approval'):
            cache.main()
        assert not (tmp_path / config['output']).exists()
    else:
        cache.main()
        with zipfile.ZipFile(tmp_path / config['output'] / 'source.zip') as archive:
            assert 'ml/agrivision_ml/review.py' in archive.namelist()
        index = json.loads((tmp_path / config['output'] / 'masks.json').read_text(encoding='utf-8'))
        assert [r['sha256'] for r in index['masks']] == [r['sha256'] for r in rows]
        assert all(r['auto_screened_pending_human'] for r in index['masks'])
        assert len(list((tmp_path / config['cache']).glob('*.png'))) == 4
        assert all(cache.sha(tmp_path / r['path']) == r['sha256'] for r in rows)
