"""Dataset layout audits must distinguish image reuse from accidental split leakage."""
import csv
import json
from pathlib import Path

from scripts.audit_dataset_layout import audit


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
