import csv
import hashlib

import pytest

from scripts import classification_ladder as ladder


ENV = 'AGRIVISION_REVIEWER_IDS'


def configure(monkeypatch, configured):
    if configured is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, configured)


@pytest.mark.parametrize('reviewer, configured', [('independent_gpt_6_1_sol', None), ('independent_gpt_6_3astra', 'independent_gpt_6_3astra'), ('independent_gemini_neon', 'independent_gpt_6_1_sol,independent_gemini_neon')])
def test_approval_does_not_authorize_changed_code_or_phase(monkeypatch, reviewer, configured):
    configure(monkeypatch, configured)
    identity = {'phase': 'prepare', 'code': 'a'}
    receipt = {'decision': 'conditionally_approved', 'identity': identity,
               'conditions_satisfied': True, 'reviewer': reviewer}
    ladder.require_approval(receipt, identity)
    with pytest.raises(PermissionError):
        ladder.require_approval(receipt, {**identity, 'phase': 'probe'})
    with pytest.raises(PermissionError):
        ladder.require_approval({**receipt, 'conditions_satisfied': False}, identity)
    monkeypatch.setenv(ENV, 'independent_gemini_neon' if reviewer != 'independent_gemini_neon'
                       else 'independent_gpt_6_3astra')
    with pytest.raises(PermissionError, match='reviewer'):
        ladder.require_approval(receipt, identity)


def test_csv_bytes_preserve_unicode_and_canonical_columns():
    row = {'path': '叶片/a.jpg', 'label': 'healthy', 'group': 'a', 'sha256': '123', 'split': 'train'}
    parsed = list(csv.DictReader(ladder.csv_content([row]).decode('utf-8').splitlines()))
    assert parsed == [row]
    assert b'\r' not in ladder.csv_content([row])


def test_paths_cannot_escape_repository():
    with pytest.raises(ValueError):
        ladder.contained('../not-a-dataset')


def test_run_cannot_replace_existing_or_write_code_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, 'ROOT', tmp_path)
    with pytest.raises(ValueError):
        ladder.new_run(tmp_path / 'ml/accidental-output')
    output = tmp_path / 'artifacts/experiments/a'
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        ladder.new_run(output)


def test_prepare_never_overwrites_existing_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, 'ROOT', tmp_path)
    monkeypatch.setattr(ladder, 'radish_five_plan', lambda _: ([], {}))
    destination = tmp_path / 'data/radish/prepared-5class'
    destination.mkdir(parents=True)
    marker = destination / 'manifest.csv'
    marker.write_bytes(b'protected\n')
    with pytest.raises(FileExistsError):
        ladder.prepare({'crop': 'radish', 'prepared': str(destination)}, tmp_path)
    assert marker.read_bytes() == b'protected\n'


@pytest.fixture
def metadata_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, 'ROOT', tmp_path)
    prepared = tmp_path / 'data/radish/prepared'
    prepared.mkdir(parents=True)
    known = ['healthy', 'radish_black_leaf_spot', 'radish_downy_mildew', 'radish_flea_beetle']
    original = []
    for label in known:
        for split in ('train', 'val', 'test'):
            key = label + '-' + split
            original.append({'path': 'data/' + key + '.jpg', 'label': label, 'group': key,
                             'sha256': hashlib.sha256(key.encode()).hexdigest(), 'split': split})
    mosaic = [{'path': 'data/mosaic-' + group + '.jpg', 'label': 'radish_mosaic', 'group': group,
               'sha256': hashlib.sha256(group.encode()).hexdigest(), 'split': 'test'} for group in ('a', 'b')]
    for name, rows in [('manifest.csv', original), ('sources.csv', original),
                       ('unsupported-mosaic.csv', mosaic), ('unsupported-mosaic-sources.csv', mosaic)]:
        (prepared / name).write_bytes(ladder.csv_content(rows))
    config = {'labels': {label: label for label in [*known, 'radish_mosaic_virus']},
              'mosaic_group_roles': {'a': 'train', 'b': 'val'},
              'expected_counts_before_global_overlap_exclusion': {'train': 5, 'val': 5},
              'expected_groups_before_global_overlap_exclusion': {'train': 5, 'val': 5}}
    return config, original, prepared


def test_metadata_plan_preserves_original_roles_and_mosaic_whole_groups(metadata_fixture):
    config, original_rows, _ = metadata_fixture
    rows, audit = ladder.radish_five_plan(config)
    assert audit['counts'] == {'train': 5, 'val': 5}
    original = {r['path']: r for r in original_rows}
    for row in rows:
        if row['path'] in original:
            assert row == original[row['path']]
    mosaic = [r for r in rows if r['label'] == 'radish_mosaic_virus']
    assert len(mosaic) == 2
    assert {r['group'] for r in mosaic if r['split'] == 'train'}.isdisjoint(
        {r['group'] for r in mosaic if r['split'] == 'val'})
    assert audit['original_four_class_test_excluded'] == 4
    assert audit['fresh_final_test_available'] is False


def test_plan_rejects_known_final_link_even_when_source_table_matches(metadata_fixture):
    config, original, prepared = metadata_fixture
    original[0]['group'] = original[2]['group']
    for name in ('manifest.csv', 'sources.csv'):
        (prepared / name).write_bytes(ladder.csv_content(original))
    with pytest.raises(ValueError, match='final-linked'):
        ladder.radish_five_plan(config)


@pytest.fixture
def quarantine_fixture(metadata_fixture):
    config, original, prepared = metadata_fixture
    extra = {**original[0], 'path': 'data/extra-train.jpg', 'sha256': hashlib.sha256(b'extra').hexdigest()}
    original.append(extra)
    for name in ('manifest.csv', 'sources.csv'):
        (prepared / name).write_bytes(ladder.csv_content(original))
    config['expected_counts_before_global_overlap_exclusion'] = {'train': 6, 'val': 5}
    config['prepared'] = 'data/radish/prepared-5class'
    config['manifest'] = config['prepared'] + '/manifest-admitted.csv'
    config['inputs'] = {}
    candidate_rows, _ = ladder.radish_five_plan(config)
    destination = ladder.contained(config['prepared'])
    destination.mkdir()
    candidate = destination / 'manifest.csv'
    candidate.write_bytes(ladder.csv_content(candidate_rows))
    q = prepared / 'quarantine.csv'
    q.write_bytes(ladder.csv_content([extra]))
    config['quarantine'] = {'path': str(q), 'sha256': ladder.sha(q), 'count': 1,
        'input_manifest_sha256': ladder.sha(candidate),
        'expected_counts_after': {'train': 5, 'val': 5}, 'expected_groups_after': {'train': 5, 'val': 5},
        'coverage_complete': False}
    return config, extra, candidate, q


def test_quarantine_excludes_only_exact_reviewed_train_rows_and_preserves_val_roles(quarantine_fixture):
    config, extra, candidate, _ = quarantine_fixture
    before = ladder.read_csv(candidate)
    rows, audit = ladder.radish_five_plan(config)
    assert extra['sha256'] not in {r['sha256'] for r in rows}
    assert [r for r in rows if r['split'] == 'val'] == [r for r in before if r['split'] == 'val']
    assert audit['overlap_removed_against_val_test'] == 1
    assert audit['counts_before_quarantine'] == {'train': 6, 'val': 5}


def test_quarantine_rejects_same_sha_with_wrong_path_or_label(quarantine_fixture):
    config, extra, _, q = quarantine_fixture
    q.write_bytes(ladder.csv_content([{**extra, 'label': 'radish_mosaic_virus'}]))
    config['quarantine']['sha256'] = ladder.sha(q)
    with pytest.raises(ValueError, match='fixed train identity'):
        ladder.radish_five_plan(config)


def test_admission_creates_exact_planned_bytes_without_replacing_candidate(quarantine_fixture, tmp_path):
    config, _, candidate, _ = quarantine_fixture
    protected = candidate.read_bytes()
    rows, audit = ladder.radish_five_plan(config)
    plan = ladder.admission_plan(config, rows, audit)
    ladder.admit(config, tmp_path)
    assert candidate.read_bytes() == protected
    assert ladder.manifest_path(config).read_bytes() == ladder.csv_content(rows)
    assert candidate.with_name('admission.json').read_bytes() == ladder.json_bytes(plan)
    with pytest.raises(FileExistsError):
        ladder.admit(config, tmp_path)


def test_metadata_facts_annotation_preserves_predictions_weights_and_release_flags(quarantine_fixture, tmp_path):
    config, _, _, _ = quarantine_fixture
    config.update(output='artifacts/experiments/test', organ='leaf')
    config['quarantine']['known_missing_protected_identities'] = 2
    ladder.admit(config, tmp_path)
    bundle = ladder.contained(config['output']) / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'weights.pt').write_bytes(b'unchanged-weights')
    metadata = {'development_only': True, 'validated': False, 'field_verified': False,
                'threshold': .8, 'margin': .2, 'temperature': 1., 'labels': ['a', 'b']}
    ladder.write(bundle / 'metadata.json', metadata)
    before = ladder.sha(bundle / 'metadata.json')
    ladder.annotate_metadata(config, bundle)
    annotated = ladder.load(bundle / 'metadata.json')
    assert all(annotated[key] == value for key, value in metadata.items())
    assert annotated['low_group_warning'] is True
    assert annotated['fingerprint_coverage_complete'] is False
    assert (bundle / 'weights.pt').read_bytes() == b'unchanged-weights'
    receipt = ladder.load(bundle / 'metadata-annotation.json')
    assert receipt['before_sha256'] == before and receipt['after_sha256'] == ladder.sha(bundle / 'metadata.json')
    ladder.annotate_metadata(config, bundle)
    assert ladder.load(bundle / 'metadata-annotation.json') == receipt  # no repeated history
