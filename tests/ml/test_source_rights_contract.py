"""PR6 entry adapter over the exact same synthetic source row used by PR11."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from ml.agrivision_ml.source_rights import MAPPING_SCHEMA, SOURCE_MAPPING, SOURCE_TABLE, digest, source_rights
from ml.agrivision_ml.source_evidence import verify_source_identity
from source_evidence_fixtures import source_evidence_fixture


def installed_contract(root):
    fixture = source_evidence_fixture(root)
    entry = {**fixture['expected'], 'dataset_id': fixture['record']['dataset_id'],
             'catalog_record_sha256': digest(fixture['record']), 'evidence': [fixture['evidence']]}
    row = {**fixture['samples'][0], 'source': fixture['expected']['source_version'], 'split': 'train',
           'label': 'a', 'group': 'conservative-near-1'}
    return fixture, entry, row


def save_contract(root, fixture, entry):
    table = root / SOURCE_TABLE
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(json.dumps(fixture['record']) + '\n', encoding='utf-8')
    mapping = root / SOURCE_MAPPING
    mapping.parent.mkdir(parents=True, exist_ok=True)
    mapping.write_text(json.dumps({'schema': MAPPING_SCHEMA, 'version': 'fixture-v1', 'entries': [entry]}), encoding='utf-8')


@pytest.mark.parametrize('field', ['evidence_file', 'evidence', 'evidence_path'])
def test_admission_entry_consumes_public_shared_fixture_without_reading_originals(tmp_path, monkeypatch, field):
    fixture, entry, row = installed_contract(tmp_path)
    for item in fixture['record']['allowed_uses'].values():
        paths = item.pop('evidence_file')
        item[field] = paths[0] if field == 'evidence_path' else paths
    entry['catalog_record_sha256'] = digest(fixture['record'])
    save_contract(tmp_path, fixture, entry)
    original_open = Path.open

    def no_media(path, *args, **keywords):
        assert path.suffix not in ('.jpg', '.png', '.zip'), 'original media must not be opened'
        return original_open(path, *args, **keywords)

    monkeypatch.setattr(Path, 'open', no_media)
    verdict = source_rights(tmp_path, [row], 'production_candidate')
    assert verdict['ok'] is True
    bound = verdict['identity']['source_identities']['source-a-v1']
    assert bound['source_release'] == 'v1' and bound['publication_id'] == fixture['expected']['publication_id']
    assert bound['originals'] == fixture['samples']
    assert verdict['identity']['evidence_sha256'] == {fixture['evidence']['path']: fixture['evidence']['sha256']}


@pytest.mark.parametrize('fault', ['missing_release', 'missing_publication_id', 'wrong_release_self_consistent', 'cross_source_self_consistent',
    'publication_id', 'original_sha', 'evidence_bytes', 'use_b_mapping_a', 'use_b_publication_b_mapping_a',
    'missing_expected_hash', 'alias_conflict', 'mapping_evidence_hash', 'original_manifest_hash'])
def test_admission_entry_refuses_release_original_and_fixed_use_evidence_conflicts(tmp_path, fault):
    fixture, entry, row = installed_contract(tmp_path)
    record = fixture['record']
    if fault == 'missing_release':
        del entry['source_release']
    elif fault == 'missing_publication_id':
        del entry['publication_id']
    elif fault == 'wrong_release_self_consistent':
        entry['source_release'] = record['source_identity']['source_release'] = 'nonempty-wrong-v2'
    elif fault == 'cross_source_self_consistent':
        expected_b = {'source_version': 'source-b-v1', 'source_release': 'v1', 'publication_id': 'example.invalid/source-b/1'}
        record['source_identity'].update(expected_b)
        sample_b = {**fixture['samples'][0], 'source_version': 'source-b-v1'}
        inventory_path = tmp_path / fixture['inventory']['path']
        inventory_path.write_text(json.dumps(sample_b) + '\n', encoding='utf-8')
        inventory = {'path': fixture['inventory']['path'], 'sha256': hashlib.sha256(inventory_path.read_bytes()).hexdigest()}
        record['source_identity']['originals_manifest'] = inventory
        publication_path = tmp_path / fixture['publication']['path']
        publication = json.loads(publication_path.read_text(encoding='utf-8'))
        publication.update(expected_b, originals_manifest=inventory)
        publication_path.write_text(json.dumps(publication), encoding='utf-8')
        record['source_identity']['publication']['sha256'] = hashlib.sha256(publication_path.read_bytes()).hexdigest()
        # B的发布、原件及摘要链自身有效；仍不能挂在A的明确来源版本之下。
        assert verify_source_identity(record, [sample_b], root=tmp_path, **expected_b)['source_version'] == 'source-b-v1'
        entry['publication_id'] = expected_b['publication_id']
    elif fault == 'publication_id':
        entry['publication_id'] = 'example.invalid/source-b/1'
    elif fault == 'original_sha':
        row['sha256'] = '0' * 64
    elif fault == 'evidence_bytes':
        (tmp_path / fixture['evidence']['path']).write_text('changed actual evidence', encoding='utf-8')
    elif fault.startswith('use_b'):
        (tmp_path / 'evidence/b.txt').write_text('other source B evidence', encoding='utf-8')
        other = {'path': 'evidence/b.txt', 'sha256': hashlib.sha256(b'other source B evidence').hexdigest()}
        record['allowed_uses']['training'].update(evidence_file=[other['path']], evidence_sha256={other['path']: other['sha256']})
        if fault == 'use_b_publication_b_mapping_a':
            publication = json.loads((tmp_path / fixture['publication']['path']).read_text(encoding='utf-8'))
            publication['use_evidence']['training'] = [other]
            path = tmp_path / fixture['publication']['path']
            path.write_text(json.dumps(publication), encoding='utf-8')
            record['source_identity']['publication']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif fault == 'missing_expected_hash':
        del record['allowed_uses']['training']['evidence_sha256']
    elif fault == 'alias_conflict':
        record['allowed_uses']['training']['evidence_path'] = 'other.txt'
    elif fault == 'mapping_evidence_hash':
        entry['evidence'] = [copy.deepcopy(fixture['evidence'])]
        entry['evidence'][0]['sha256'] = '0' * 64
    else:
        record['source_identity']['originals_manifest']['sha256'] = '0' * 64
    entry['catalog_record_sha256'] = digest(record)
    save_contract(tmp_path, fixture, entry)
    verdict = source_rights(tmp_path, [row], 'research')
    assert verdict['ok'] is False and verdict['problems']
    assert all(item['reason'] == '权利待核' for item in verdict['problems'])


@pytest.mark.parametrize('fault', [None, 'missing_original_sha', 'missing_root', 'unknown_root', 'null_root', 'whitespace_root',
                                  'working_sha_substituted', 'known_derived_without_original'])
def test_original_metadata_is_resolved_from_explicit_root_without_using_working_digest(tmp_path, fault):
    fixture, entry, row = installed_contract(tmp_path)
    row.update(path='working/resized.jpg', sha256=hashlib.sha256(b'working image').hexdigest(), source_root='originals',
               source_path='source-a.jpg', source_sha256=fixture['samples'][0]['sha256'])
    if fault == 'missing_original_sha':
        del row['source_sha256']
    elif fault == 'missing_root':
        del row['source_root']
    elif fault in ('unknown_root', 'null_root', 'whitespace_root'):
        row['source_root'] = {'unknown_root': 'unknown', 'null_root': None, 'whitespace_root': ' '}[fault]
    elif fault == 'working_sha_substituted':
        row['source_sha256'] = row['sha256']
    elif fault == 'known_derived_without_original':
        del row['source_path']
        del row['source_sha256']
        row['parent_image_id'] = fixture['samples'][0]['sha256']
    save_contract(tmp_path, fixture, entry)
    verdict = source_rights(tmp_path, [row], 'research')
    assert verdict['ok'] is (fault is None)


@pytest.mark.parametrize('fault', [None, 'member', 'archive_sha256', 'crop_box', 'missing_archive_sha256'])
def test_archive_member_digest_and_crop_are_bound_without_opening_archive(tmp_path, fault):
    fixture, entry, row = installed_contract(tmp_path)
    archive_fields = {'archive': 'archives/source-a.zip', 'member': 'leaf.jpg',
                      'archive_sha256': hashlib.sha256(b'archive fixture').hexdigest(), 'crop_box': [0, 0, 8, 8]}
    row.update(archive_fields)
    inventory_row = {**fixture['samples'][0], **archive_fields}
    path = tmp_path / fixture['inventory']['path']
    path.write_text(json.dumps(inventory_row) + '\n', encoding='utf-8')
    inventory = {'path': fixture['inventory']['path'], 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    fixture['record']['source_identity']['originals_manifest'] = inventory
    publication_path = tmp_path / fixture['publication']['path']
    publication = json.loads(publication_path.read_text(encoding='utf-8'))
    publication['originals_manifest'] = inventory
    publication_path.write_text(json.dumps(publication), encoding='utf-8')
    fixture['record']['source_identity']['publication']['sha256'] = hashlib.sha256(publication_path.read_bytes()).hexdigest()
    entry['catalog_record_sha256'] = digest(fixture['record'])
    if fault == 'member':
        row['member'] = 'other-leaf.jpg'
    elif fault == 'archive_sha256':
        row['archive_sha256'] = '0' * 64
    elif fault == 'crop_box':
        row['crop_box'] = [0, 0, 4, 4]
    elif fault == 'missing_archive_sha256':
        del row['archive_sha256']
    save_contract(tmp_path, fixture, entry)
    assert source_rights(tmp_path, [row], 'research')['ok'] is (fault is None)
