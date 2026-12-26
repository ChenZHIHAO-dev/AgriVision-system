"""Dataset layout audits must distinguish image reuse from accidental split leakage."""
import csv
import json
from pathlib import Path

import pytest

from scripts.audit_dataset_layout import audit


def test_shared_metadata_discovery_includes_3_0_and_prunes_raw(tmp_path):
    from scripts.audit_dataset_layout import discover_manifests, manifest_catalog
    from scripts.inventory_training_data import manifest_catalog as inventory_catalog
    legacy=tmp_path/'data/maize/prepared-multisource'
    legacy.mkdir(parents=True)
    (legacy/'manifest.csv').write_text('path,label,group,sha256,split\na.jpg,healthy,g,sha,train\n')
    current=tmp_path/'data/datasets/disease/maize/v20261227-01'
    current.mkdir(parents=True)
    (current/'manifest.jsonl').write_text(json.dumps({'path':'unopened.jpg','label':'healthy',
        'group_declared':'g','sha256':'sha','split':'train','usage':'train','source_version':'author-v1'})+'\n')
    raw=tmp_path/'data/maize/sources/source/prepared'
    raw.mkdir(parents=True)
    (raw/'manifest.csv').write_text('THIS SOURCE TREE MUST NOT BE PARSED')
    found=discover_manifests(tmp_path/'data')
    assert found==sorted([legacy/'manifest.csv',current/'manifest.jsonl'])
    catalog=manifest_catalog(tmp_path)
    assert inventory_catalog is manifest_catalog
    assert sum(x['rows'] for x in catalog['manifests'])==2
    assert catalog['manifests'][0]['independent_collection_groups'] is None
    assert len(catalog['coverage']['formats'])==3


def test_3_0_is_metadata_only_without_physical_or_split_clearance(tmp_path):
    target=tmp_path/'data/datasets/disease/radish/v20261227-01'
    target.mkdir(parents=True)
    rows=[{'path':'outside-or-missing.jpg','sha256':'same','label':'healthy',
           'group_declared':'same-group','split':split} for split in ('train','dev')]
    (target/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=audit(tmp_path)
    assert result['errors']==[]  # No physical/leak scan was claimed or attempted.
    entry=result['workspaces'][0]
    assert entry['rows']==2 and entry['task']=='declared_3_0_metadata'
    assert 'not performed' in entry['physical_checks']
    assert entry['independent_collection_groups'] is None


@pytest.mark.parametrize('name',['sources','RAW','Raw_Data','images','cache','.cache','archive','_downloads'])
def test_original_and_cache_subtrees_are_not_parsed(tmp_path,name):
    from scripts.audit_dataset_layout import discover_manifests,manifest_catalog
    forbidden=tmp_path/'data'/name/'prepared'
    forbidden.mkdir(parents=True)
    (forbidden/'manifest.csv').write_text('invalid and must never be parsed')
    assert discover_manifests(tmp_path/'data')==[]
    assert manifest_catalog(tmp_path)['manifests']==[]


def test_linked_directory_and_manifest_are_pruned_before_reading(tmp_path,monkeypatch):
    from scripts.audit_dataset_layout import discover_manifests
    directory=tmp_path/'data/external-link/prepared'
    directory.mkdir(parents=True)
    (directory/'manifest.csv').write_text('unreadable source metadata')
    file=tmp_path/'data/direct/prepared/manifest.csv'
    file.parent.mkdir(parents=True); file.write_text('unreadable linked metadata')
    actual=Path.is_symlink
    monkeypatch.setattr(Path,'is_symlink',lambda p:p in {directory.parent,file} or actual(p))
    assert discover_manifests(tmp_path/'data')==[]


def test_actual_symlink_is_not_followed_when_platform_permits(tmp_path):
    from scripts.audit_dataset_layout import discover_manifests
    outside=tmp_path/'outside/prepared'; outside.mkdir(parents=True)
    (outside/'manifest.csv').write_text('not authorized metadata')
    data=tmp_path/'data'; data.mkdir()
    try:
        (data/'alias').symlink_to(outside.parent,target_is_directory=True)
    except OSError as error:
        pytest.skip('Host symlink privilege unavailable: '+str(error))
    assert discover_manifests(data)==[]


def workspace(root, name, rows, data_root='.'):
    target=root/'data'/name/'prepared'
    target.mkdir(parents=True)
    (target/'manifest.report.json').write_text(json.dumps({'data_root':data_root}))
    with (target/'manifest.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','label','group','sha256','split'])
        writer.writeheader();writer.writerows(rows)


def test_shared_source_is_referenced_without_copying_and_cross_task_reuse_is_visible(tmp_path):
    image=tmp_path/'data/radish/sources/author/raw/leaf.jpg'
    image.parent.mkdir(parents=True);image.write_bytes(b'original')
    row={'path':image.relative_to(tmp_path).as_posix(),'label':'healthy','group':'leaf-1',
         'sha256':'declared-identity','split':'test'}
    workspace(tmp_path,'radish',[row])
    workspace(tmp_path,'crop-identification/leaf-expansion',[dict(row,label='radish',split='train')])
    before=sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*'))
    result=audit(tmp_path)
    assert result['errors']==[]
    assert result['shared_image_paths']==1
    assert result['cross_workspace_split_reuse']==1
    assert result['declared_identical_bytes_in_multiple_paths']==0
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*'))==before
    assert image.read_bytes()==b'original'


def test_audit_rejects_path_escape_and_same_group_across_splits(tmp_path):
    image=tmp_path/'data/a.jpg';image.parent.mkdir();image.write_bytes(b'image')
    row={'path':'data/a.jpg','label':'disease','group':'same-leaf','sha256':'sha-a','split':'train'}
    workspace(tmp_path,'wheat',[row,dict(row,split='val'),
                                dict(row,path='../outside.jpg',group='other',sha256='sha-c')])
    kinds={e['kind'] for e in audit(tmp_path)['errors']}
    assert kinds=={'image_path_escape','within_workspace_split_leak'}


def test_detection_uses_data_root_and_never_infers_healthy_from_empty_boxes(tmp_path):
    image=tmp_path/'data/carrot/sources/a.png';image.parent.mkdir(parents=True);image.write_bytes(b'image')
    target=tmp_path/'data/carrot/optima-detection/prepared';target.mkdir(parents=True)
    (target/'manifest.json').write_text(json.dumps([{'path':'carrot/sources/a.png',
        'label':'carrot_alternaria_leaf_blight','sha256':'sha','split':'val','group_id':'date-1','boxes_xyxy':[]}]))
    result=audit(tmp_path)
    assert result['errors']==[]
    assert result['workspaces'][0]['task']=='disease_detection'
    assert result['workspaces'][0]['groups_per_class']=={'carrot_alternaria_leaf_blight':1}
    assert result['workspaces'][0]['class_distribution']=={
        'carrot_alternaria_leaf_blight': {'val': {
            'images': 1, 'declared_groups': 1, 'declared_unique_bytes': 1}}}


def test_class_support_distinguishes_repeated_frames_from_groups(tmp_path):
    image=tmp_path/'data/a.jpg';image.parent.mkdir();image.write_bytes(b'image')
    row={'path':'data/a.jpg','label':'disease','group':'leaf-1','sha256':'same-bytes','split':'train'}
    workspace(tmp_path,'wheat',[row,dict(row),dict(row,label='healthy',group='leaf-2',split='train')])
    result=audit(tmp_path)
    support=result['workspaces'][0]['class_distribution']
    assert support['disease']['train']=={'images':2,'declared_groups':1,'declared_unique_bytes':1}
    assert support['healthy']['train']['images']==1


def test_shared_path_cannot_claim_different_content_in_two_workspaces(tmp_path):
    image=tmp_path/'data/source.jpg';image.parent.mkdir();image.write_bytes(b'image')
    row={'path':'data/source.jpg','label':'healthy','group':'leaf','sha256':'old','split':'train'}
    workspace(tmp_path,'radish',[row])
    workspace(tmp_path,'crop-identification/leaf-expansion',[dict(row,label='radish',sha256='new')])
    assert {'kind':'conflicting_image_identity','path':'data/source.jpg'} in audit(tmp_path)['errors']


def test_image_cannot_escape_declared_image_root_even_inside_repository(tmp_path):
    image=tmp_path/'data/other.jpg';image.parent.mkdir();image.write_bytes(b'image')
    row={'path':'../../../other.jpg','label':'healthy','group':'leaf','sha256':'sha','split':'train'}
    workspace(tmp_path,'wheat',[row],data_root='data/wheat/prepared/images')
    result=audit(tmp_path)
    assert [e['kind'] for e in result['errors']]==['image_path_escape']
