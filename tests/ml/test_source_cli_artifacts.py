"""Opt-in interoperability regression over pinned, actual CLI diagnostic outputs.

AGRIVISION_SOURCE_CLI_PACKAGE and AGRIVISION_SOURCE_CLI_PACKAGE_SHA256 identify the immutable
synthetic producer fixture. No producer rebuild, image/model access, signing or file mutation.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from ml.agrivision_ml.frozen_dataset import read_original_metadata, verify_frozen_manifest
from ml.agrivision_ml.source_evidence import canonical_sha256, verify_source_identity
from ml.agrivision_ml.source_rights import original_sample


PACKAGE_PATH = os.environ.get('AGRIVISION_SOURCE_CLI_PACKAGE')
PACKAGE_SHA256 = os.environ.get('AGRIVISION_SOURCE_CLI_PACKAGE_SHA256')


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if PACKAGE_PATH:
    if not PACKAGE_SHA256 or file_sha256(PACKAGE_PATH) != PACKAGE_SHA256:
        raise ValueError('CLI fixture package requires its explicit expected SHA256')
    PACKAGE = json.loads(Path(PACKAGE_PATH).read_text(encoding='utf-8'))
    CASES = PACKAGE['cases']
else:
    PACKAGE, CASES = None, [None]


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['case'] if case else 'explicit-cli-package-not-provided')
def test_actual_cli_outputs_roundtrip_without_inferred_roots_or_admission(case):
    if case is None:
        pytest.skip('Explicit pinned synthetic CLI artifact package not provided')
    root, directory = Path(case['root']).resolve(), Path(case['directory']).resolve()
    assert case['head'] == PACKAGE['producer_head'] and case['returncode'] == 0
    assert directory.is_relative_to(root)
    for name, expected in case['files_sha256'].items():
        path = (root / name).resolve()
        assert path.is_relative_to(root) and path.suffix in ('.json', '.jsonl', '.csv', '.md', '.log')
        assert file_sha256(path) == expected
    metadata = read_original_metadata(directory, root=root)
    assert metadata['metadata_only'] is True and metadata['admitted'] is False
    assert metadata['source_root'] == case['expected_source_root'] == case['written_source_root']
    assert metadata['diagnostic'] is True
    assert all(row['usage'] == 'reference' and row['diagnostic'] is True for row in metadata['rows'])
    catalog = {row['dataset_id']: row for row in (
        json.loads(line) for line in Path(case['catalog']).read_text(encoding='utf-8').splitlines())}
    observed = {}
    for expected in case['expected_source_identity']:
        source = expected['source_version']
        record = catalog[expected['dataset_id']]
        assert canonical_sha256(record) == expected['catalog_record_sha256']
        try:
            originals = [original_sample(row) for row in metadata['rows'] if row['source'] == source]
            verify_source_identity(record, originals, root=root, **{
                key: expected[key] for key in ('source_version', 'source_release', 'publication_id')})
            observed[source] = True
        except (ValueError, TypeError, KeyError, OSError):
            observed[source] = False
    assert observed == case['expected_original_binding']
    labels = list(json.loads(Path(case['labels']).read_text(encoding='utf-8'))['labels'])
    with pytest.raises(PermissionError):
        verify_frozen_manifest(directory, version=directory.name, root=root,
                               data_root=root / metadata['data_root'], labels=labels)
    assert not (directory / 'freeze.json').exists() and not (directory / 'admission.jsonl').exists()
    assert all(file_sha256(root / name) == expected for name, expected in case['files_sha256'].items())
