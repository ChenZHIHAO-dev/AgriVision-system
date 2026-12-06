"""Synthetic ZIP audits must preserve source bytes and distinguish labels from truth."""
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image, PngImagePlugin
import pytest

from scripts.audit_source_archive import audit_archive, main


def photo(*, comment=None, orientation=None):
    image = Image.new('RGB', (13, 7), (25, 80, 120))
    image.putpixel((0, 0), (255, 10, 2))
    output = BytesIO()
    options = {}
    if comment:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('source note', comment)
        options['pnginfo'] = metadata
    if orientation:
        exif = Image.Exif()
        exif[274] = orientation
        options['exif'] = exif
    image.save(output, 'PNG', **options)
    return output.getvalue()


def make_zip(path, items):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as stream:
        for name, content in items:
            stream.writestr(name, content)
    return path


@pytest.mark.parametrize('workers', [1, 4])
def test_duplicates_bad_images_and_source_preservation(tmp_path, workers):
    content = photo()
    archive = make_zip(tmp_path/'source.zip', [
        ('dataset/a/one.png', content), ('dataset/b/two.png', content),
        ('dataset/b/metadata.png', photo(comment='same pixels, different bytes')),
        ('dataset/c/bad.jpg', b'not an image'), ('README.txt', b'keep source license'),
    ])
    before = archive.read_bytes()
    output = tmp_path/'report'
    result = audit_archive(archive, output, workers=workers)
    assert archive.read_bytes() == before
    assert sorted(path.name for path in output.iterdir()) == ['images.csv', 'summary.json']
    assert sorted(path.name for path in tmp_path.iterdir()) == ['report', 'source.zip']
    assert result['image_members'] == 4 and result['decoded_images'] == 3 and result['bad_images'] == 1
    assert result['crc_failures'] == 0
    assert result['source_labels']['b'] == {'images': 2, 'ok': 2}
    assert result['exact_byte_duplicates']['duplicate_sets'] == 1
    assert result['exact_byte_duplicates']['cross_source_label_sets'] == 1
    assert result['exact_byte_duplicates']['extra_member_copies'] == 1
    assert result['exif_rgb_pixel_duplicates']['extra_member_copies'] == 2
    assert result['archive_sha256'] is None
    rows = list(csv.DictReader((output/'images.csv').open(encoding='utf-8')))
    assert rows[0]['byte_sha256'] == hashlib.sha256(content).hexdigest()
    assert (rows[0]['width'], rows[0]['height']) == ('13', '7')
    assert rows[-1]['crc_ok'] == 'True' and rows[-1]['status'] == 'bad'
    assert 'UnidentifiedImageError' in rows[-1]['error']
    assert json.loads((output/'summary.json').read_text()) == result
    with pytest.raises(FileExistsError):
        audit_archive(archive, output)


def test_exif_rgb_pixel_identity_and_archive_hash(tmp_path):
    original = photo(orientation=6)
    # Create an independent lossless file with the same normalized orientation.
    with Image.open(BytesIO(photo())) as image:
        buffer = BytesIO()
        image.transpose(Image.Transpose.ROTATE_270).save(buffer, 'PNG')
    archive = make_zip(tmp_path/'source.zip', [
        ('dataset/a/oriented.png', original), ('dataset/b/rotated.png', buffer.getvalue()),
    ])
    result = audit_archive(archive, tmp_path/'report', label_depth=2, hash_archive=True)
    assert result['archive_sha256'] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert result['archive_hash_mode'] == 'computed_once_at_start'
    assert result['exif_rgb_pixel_duplicates']['duplicate_sets'] == 1
    assert result['exact_byte_duplicates']['duplicate_sets'] == 0
    assert set(result['source_labels']) == {'dataset/a', 'dataset/b'}
    rows = list(csv.DictReader((tmp_path/'report/images.csv').open()))
    assert {(r['width'], r['height']) for r in rows} == {('7', '13')}


@pytest.mark.parametrize('member', ['../escape.png', '/absolute.png', 'C:/escape.png', r'a\..\escape.png'])
def test_unsafe_paths_rejected_before_output(tmp_path, member):
    archive = make_zip(tmp_path/'source.zip', [(member, photo())])
    with pytest.raises(ValueError, match='Unsafe'):
        audit_archive(archive, tmp_path/'report')
    assert not (tmp_path/'report').exists()
    assert not (tmp_path.parent/'escape.png').exists()


def test_duplicate_names_and_no_image_package_rejected(tmp_path):
    with pytest.warns(UserWarning, match='Duplicate'):
        archive = make_zip(tmp_path/'duplicate.zip', [('a.png', photo()), ('a.png', photo())])
    with pytest.raises(ValueError, match='Duplicate ZIP'):
        audit_archive(archive, tmp_path/'report')
    archive = make_zip(tmp_path/'empty.zip', [('LICENSE.txt', b'license')])
    with pytest.raises(ValueError, match='no recognized image'):
        audit_archive(archive, tmp_path/'report')
    assert not (tmp_path/'report').exists()


def test_crc_failure_is_reported_not_silently_accepted(tmp_path):
    content = photo()
    archive = make_zip(tmp_path/'corrupt.zip', [('a/image.png', content)])
    corrupt = bytearray(archive.read_bytes())
    corrupt[corrupt.index(content) + len(content)//2] ^= 1
    archive.write_bytes(corrupt)
    result = audit_archive(archive, tmp_path/'report', max_pixels=1)
    assert result['crc_failures'] == result['bad_images'] == 1
    assert result['oversized_images'] == result['needs_review_images'] == 0
    row = next(csv.DictReader((tmp_path/'report/images.csv').open()))
    assert row['byte_sha256'] == '' and row['rgb_pixel_sha256'] == ''
    assert 'CRC' in row['error']


def test_default_does_not_hash_archive_or_open_any_prepared_images(tmp_path, monkeypatch):
    from scripts import audit_source_archive as audit
    archive = make_zip(tmp_path/'source.zip', [('a/image.png', photo())])
    monkeypatch.setattr(audit, 'archive_sha256', lambda _: pytest.fail('whole archive hash is opt in'))
    real_read = Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda path: pytest.fail('no disk image reads or whole ZIP read_bytes'))
    assert main(['--archive', str(archive), '--output', str(tmp_path/'report')]) == 0
    monkeypatch.setattr(Path, 'read_bytes', real_read)


def test_partial_and_invalid_worker_settings_rejected(tmp_path):
    archive = make_zip(tmp_path/'source.zip.part', [('a.png', photo())])
    with pytest.raises(ValueError, match='partial'):
        audit_archive(archive, tmp_path/'report')
    for options in [{'workers': 0}, {'workers': 5}, {'label_depth': 0}]:
        with pytest.raises(ValueError, match='workers'):
            audit_archive(archive, tmp_path/'report', **options)


def test_directory_prefix_selection_excludes_augmented_and_similarly_named_folders(tmp_path):
    original = 'Vegetable identification dataset/Original dataset/'
    archive = make_zip(tmp_path/'source.zip', [
        (original + 'a/one.png', photo()),
        ('Other reviewed source/b/two.png', photo(comment='another original')),
        ('Vegetable identification dataset/Original dataset-copy/bad.jpg', b'bad copy'),
        ('Vegetable identification dataset/Augmented dataset/bad.jpg', b'bad augmented'),
    ])
    result = audit_archive(archive, tmp_path/'report', workers=4,
                           include_prefixes=[original, 'Other reviewed source'])
    assert result['all_image_members'] == 4
    assert result['selected_image_members'] == result['image_members'] == 2
    assert result['excluded_image_members'] == 2
    assert result['bad_images'] == result['crc_failures'] == 0
    assert result['include_prefixes'] == [original, 'Other reviewed source/']
    rows = list(csv.DictReader((tmp_path/'report/images.csv').open()))
    assert {r['member'] for r in rows} == {original + 'a/one.png', 'Other reviewed source/b/two.png'}


@pytest.mark.parametrize('prefix', ['', '.', '../original', '/original', 'C:/original', 'no-such-folder'])
def test_empty_or_unsafe_prefix_selection_rejected_before_output(tmp_path, prefix):
    archive = make_zip(tmp_path/'source.zip', [('original/a.png', photo())])
    with pytest.raises(ValueError, match='prefix'):
        audit_archive(archive, tmp_path/'report', include_prefixes=[prefix])
    assert not (tmp_path/'report').exists()


def test_pixel_limit_skips_decoding_and_keeps_crc_and_byte_identity(tmp_path, monkeypatch):
    content = photo()
    archive = make_zip(tmp_path/'source.zip', [('a/image.png', content)])
    monkeypatch.setattr(Image.Image, 'load', lambda *_: pytest.fail('oversized image must not decode'))
    result = audit_archive(archive, tmp_path/'report', max_pixels=10)
    assert result['oversized_images'] == result['needs_review_images'] == 1
    assert result['bad_images'] == result['crc_failures'] == result['decoded_images'] == 0
    row = next(csv.DictReader((tmp_path/'report/images.csv').open()))
    assert row['status'] == 'needs_review' and row['crc_ok'] == 'True'
    assert row['byte_sha256'] == hashlib.sha256(content).hexdigest()
    assert row['rgb_pixel_sha256'] == ''
    assert (row['width'], row['height']) == ('13', '7')


def test_pillow_bomb_protection_classified_as_needing_review(tmp_path, monkeypatch):
    archive = make_zip(tmp_path/'source.zip', [('a/image.png', photo())])

    def bomb(*args, **kwargs):
        raise Image.DecompressionBombError('synthetic huge header')

    monkeypatch.setattr(Image, 'open', bomb)
    result = audit_archive(archive, tmp_path/'report')
    assert result['oversized_images'] == result['needs_review_images'] == 1
    assert result['bad_images'] == result['crc_failures'] == 0
    row = next(csv.DictReader((tmp_path/'report/images.csv').open()))
    assert row['byte_sha256'] and 'Pillow protection retained' in row['error']
    with pytest.raises(ValueError, match='max-pixels'):
        audit_archive(archive, tmp_path/'other', max_pixels=0)
