import copy

import pytest

from ml.agrivision_ml.preprocessing.field_manifest import compose_research_cohort, metadata_csv_bytes


def cohort():
    rows = [{'path': f'{split}-{label}.jpg', 'label': label, 'group': f'{split}-{label}',
             'sha256': f'{i:064x}', 'split': split}
            for i, (split, label) in enumerate((('train', 'a'), ('train', 'b'), ('val', 'a'), ('val', 'b'), ('test', 'a'), ('test', 'b')))]
    sources = [dict(r, source='pv') for r in rows]
    new = [{'path': 'source-new.jpg', 'label': 'a', 'group': 'publisher:example', 'sha256': 'a' * 64,
            'split': 'train', 'source_id': 'wild', 'training_admission': 'false', 'auto_screened_pending_human': 'true'}]
    external = [{'path': 'source-held.jpg', 'label': 'a', 'group': 'unknown-physical-group',
                 'sha256': 'b' * 64, 'split': 'external', 'source_id': 'doc'}]
    return rows, sources, new, external


def test_research_composition_preserves_old_roles_excludes_final_and_keeps_pending_flags():
    values = cohort(); original = copy.deepcopy(values)
    result = compose_research_cohort(*values, ['a', 'b'], crop='maize', base_prefix='data/maize/prepared/images')
    assert values == original
    assert result['report']['split_counts'] == {'train': 3, 'val': 2}
    assert result['report']['excluded_original_test_images'] == 2
    assert result['report']['external_missing_labels'] == ['b']
    assert result['sources'][-1]['training_admission'] == 'false'
    assert result['sources'][-1]['auto_screened_pending_human'] == 'true'
    assert result['manifest'][0]['path'] == 'data/maize/prepared/images/train-a.jpg'
    assert all(r['split'] != 'test' for r in result['manifest'])
    assert metadata_csv_bytes(result['manifest']) == metadata_csv_bytes(result['manifest'])


@pytest.mark.parametrize('fault', ['new_val', 'same_image', 'same_group', 'external_val', 'final_link', 'outside'])
def test_composition_rejects_role_identity_and_path_violations(fault):
    rows, sources, new, external = cohort()
    if fault == 'new_val': new[0]['split'] = 'val'
    elif fault == 'same_image': new[0]['sha256'] = rows[0]['sha256']
    elif fault == 'same_group': new[0]['group'] = rows[2]['group']
    elif fault == 'external_val': external[0]['split'] = 'val'
    elif fault == 'final_link': rows[-1]['group'] = rows[0]['group']; sources[-1]['group'] = rows[0]['group']
    else: new[0]['path'] = '../outside.jpg'
    with pytest.raises(ValueError):
        compose_research_cohort(rows, sources, new, external, ['a', 'b'], crop='maize')
