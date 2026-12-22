"""Metadata parser unit regressions; actual foreign CLI artifacts are checked separately."""
import hashlib
import json

import pytest

from ml.agrivision_ml.frozen_dataset import read_original_metadata, verify_frozen_manifest
from ml.agrivision_ml.source_evidence import SourceEvidenceError, verify_source_identity
from ml.agrivision_ml.source_rights import original_sample
from source_evidence_fixtures import source_evidence_fixture


@pytest.mark.parametrize('case', ['missing', 'none', 'unknown', 'whitespace', 'empty', 'explicit', 'wrong_original_sha', 'missing_original_sha'])
def test_metadata_reading_never_infers_original_root_or_admits_diagnostic_output(tmp_path, case):
    fixture = source_evidence_fixture(tmp_path)
    directory = tmp_path / 'docs/local/diagnostic/v20300101-01'
    directory.mkdir(parents=True)
    row = {'sample_id': 'derived-fixture', 'source_version': fixture['expected']['source_version'],
           'path': 'working/derived.jpg', 'sha256': hashlib.sha256(b'working fixture').hexdigest(),
           'source_path': 'source-a.jpg' if case == 'explicit' else 'originals/source-a.jpg',
           'source_sha256': fixture['samples'][0]['sha256'], 'parent_image_id': fixture['samples'][0]['sha256'],
           'usage': 'reference', 'diagnostic': True, 'trainable': False, 'status': 'pending', 'label': 'a'}
    provenance = {'diagnostic': True, 'training_admission': False, 'data_root': ''}
    if case != 'missing':
        provenance['source_root'] = {'none': None, 'unknown': 'unknown', 'whitespace': ' ', 'empty': '',
                                    'explicit': 'originals', 'wrong_original_sha': '', 'missing_original_sha': ''}[case]
    if case == 'wrong_original_sha':
        row['source_sha256'] = row['sha256']
    elif case == 'missing_original_sha':
        del row['source_sha256']
    (directory / 'manifest.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    (directory / 'provenance.json').write_text(json.dumps(provenance), encoding='utf-8')
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    metadata = read_original_metadata(directory, root=tmp_path)
    assert metadata['metadata_only'] is True and metadata['admitted'] is False
    assert metadata['source_root'] == provenance.get('source_root')
    assert metadata['rows'][0]['source_path'] == row['source_path']
    assert metadata['rows'][0].get('source_sha256') == row.get('source_sha256')
    if case in ('empty', 'explicit'):
        original = original_sample(metadata['rows'][0])
        checked = verify_source_identity(fixture['record'], [original], root=tmp_path, **fixture['expected'])
        assert checked['originals'][0]['path'] == 'originals/source-a.jpg'
    else:
        with pytest.raises(SourceEvidenceError):
            original = original_sample(metadata['rows'][0])
            verify_source_identity(fixture['record'], [original], root=tmp_path, **fixture['expected'])
    with pytest.raises(PermissionError):
        verify_frozen_manifest(directory, version=directory.name, root=tmp_path, data_root=tmp_path, labels=['a'])
    assert before == {path.name: path.read_bytes() for path in directory.iterdir()}
    assert not (directory / 'freeze.json').exists() and not (directory / 'admission.jsonl').exists()
