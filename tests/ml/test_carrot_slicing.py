import copy
from pathlib import Path
import pytest
from scripts.carrot_disease import slicing_diagnostic as s

def coco():
    return {'images':[{'id':i,'width':100,'height':100} for i in range(10)],
            'categories':[{'id':1}], 'annotations':[{'id':i,'image_id':i,'category_id':1,
            'bbox':[1,2,i+1,i+1],'area':(i+1)**2,'iscrowd':0} for i in range(10)]}

def test_fixed_overlay_selection_and_area_audit():
    assert s.overlay_ids(coco())==[0,5,9,1,2,3,4]
    assert s.audit_annotations(coco())['boxes']==10

@pytest.mark.parametrize('change',[{'bbox':[-1,0,2,2],'area':4},{'bbox':[99,0,2,2],'area':4},
    {'area':10000},{'image_id':500},{'category_id':2},{'bbox':[0,0,0,2],'area':0}])
def test_bad_annotations_stop_before_prediction(change):
    c=coco();c['annotations'][0].update(change)
    with pytest.raises(ValueError):s.audit_annotations(c)

def test_tiles_cover_every_original_pixel_with_final_edge_alignment():
    assert s.starts(1280)==[0,384,768]
    assert s.starts(960)==[0,384,448]
    assert len(s.tile_windows(1280,960))==9
    assert s.tile_windows(100,80)==[(0,0,100,80)]
    for length in (513,900,960,1280,1400):
        starts=s.starts(length);assert len(starts)==len(set(starts))
        assert starts[-1]+512==length and starts[0]==0
        assert all(b<=a+512 for a,b in zip(starts,starts[1:]))

def test_pixel_coordinate_round_trip_clip_and_degenerate():
    assert s.restore([10,20,80,90],(384,448),1280,960)==[394,468,464,538]
    assert s.restore([-10,-20,520,530],(768,448),1280,960)==[758,428,1280,960]
    assert s.restore([-20,0,-10,10],(0,0),1280,960) is None
    assert s.restore([2,2,1,1],(0,0),1280,960) is None
    assert s.restore([float('nan'),0,1,1],(0,0),1280,960) is None

def test_nms_class_aware_duplicates_threshold_and_total_cap():
    boxes=[[0,0,10,10]]*3+[[10,0,20,10]]
    assert s.class_nms(boxes,[.9,.8,.7,.6],[1,1,2,1])==[0,2,3]
    assert s.class_nms(boxes,[.9,.8,.7,.6],[1,1,2,1],cap=2)==[0,2]
    # Exactly .5 IoU is retained, >.5 is suppressed.
    assert s.overlap([0,0,3,1],[1,0,4,1])==.5
    assert s.class_nms([[0,0,3,1],[1,0,4,1]],[1,.9],[1,1])==[0,1]

def test_final_link_transitive_exclusion_and_no_final_path_reads(tmp_path):
    rows=[{'id':1,'sha256':'a','group_id':'train','split':'train'},
          {'id':2,'sha256':'b','group_id':'val','split':'val'},
          {'id':3,'sha256':'c','group_id':'final','split':'test'}]
    assert s.exclusion_audit(rows)['final_pixels_read']==0
    with pytest.raises(ValueError,match='Final-linked'):
        s.exclusion_audit(rows,[('b','intermediate'),('intermediate','c')])
    with pytest.raises(ValueError,match='development allowlist'):
        s.image_path({'path':'secret-final.png','split':'test'},tmp_path)
    with pytest.raises(ValueError,match='development allowlist'):
        s.image_path({'path':'../outside.png','split':'val'},tmp_path)

def test_execution_requires_identity_alignment_budget_and_gpu_ownership():
    report={'judgment_sha256':'judgment'}
    c={k:True for k in ['G1','G2','G3','G4','G5','G6','annotation_alignment_approved']}
    c.update(judgment_sha256='judgment',proposal_sha256=s.PROPOSAL_SHA,estimated_paired_seconds=100)
    ledger={'proposal_sha256':s.PROPOSAL_SHA,'judgment_sha256':'judgment',
            'limit_seconds':7200,'charged_seconds':17,'active_gpu_track':'carrot','reserved_seconds':{'carrot':1800}}
    s.check_execution(c,ledger,report)
    for key in ('G2','annotation_alignment_approved'):
        with pytest.raises(ValueError):s.check_execution({**c,key:False},ledger,report)
    with pytest.raises(ValueError):s.check_execution(c,{**ledger,'active_gpu_track':'radish'},report)
    with pytest.raises(ValueError):s.check_execution({**c,'estimated_paired_seconds':1801},ledger,report)

def test_empty_predictions_report_undefined_area_ap(tmp_path):
    pytest.importorskip('pycocotools')
    c=coco();c['info']={}
    file=tmp_path/'coco.json';s.write_new(file,c)
    preds=[{'image_id':i,'boxes':[],'scores':[],'labels':[]} for i in range(10)]
    rows=[{'id':i,'boxes_xyxy':[[1,2,i+2,i+3]]} for i in range(10)]
    m=s.metrics(file,preds,rows)
    assert m['coco']['AP_M'] is None and m['coco']['AP_S']==0
    assert m['model_output_cap']==100 and m['fixed_score_050']['fn']==10
