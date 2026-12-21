import csv
import json

import numpy as np
import pytest

from scripts import crop_expansion_heads as module


LABELS = ['wheat','maize','peanut','rice','soybean','sweet_potato','rapeseed','sesame',
          'tomato','cucumber','watermelon','pepper','grape','peach','carrot','radish',
          'eggplant','onion','potato','okra','apple','banana','cabbage','strawberry']


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def csv_file(path, rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def toy():
    config={'labels':LABELS,'field_sources':['wild'],
            'selector':{'field_labels':['apple'],'macro_floor':0.,'max_recall_drop':.05}}
    rows={'train':[{'label':l,'source':'wild','group':str(i),'split':'train'} for i,l in enumerate(LABELS)],
          'regression':[{'label':'wheat'}],
          'new_val':[{'label':'apple','source':'wild'},{'label':'carrot','source':'wild'}]}
    data={'val_y':np.array([0,20,14])}
    baseline={'recall':[1.]+[0.]*15,'accuracy':1.}
    return config,rows,data,baseline


def test_full24_prediction_steal_cannot_pass_old16_conditional_retention():
    config,rows,data,baseline=toy()
    logits=np.zeros((3,24));logits[0,0]=2;logits[0,23]=3;logits[1,20]=3
    report=module.evaluate(config,rows,data,logits,baseline)
    assert logits[0,:16].argmax()==0
    assert report['old_regression']['accuracy']==0
    assert report['eligible'] is False
    assert report['selection_score']==0


def test_fixed_supported_truth_subset_excludes_single_carrot_but_keeps_all24_argmax():
    config,rows,data,baseline=toy()
    logits=np.zeros((3,24));logits[0,0]=3;logits[1,20]=3;logits[2,20]=3
    report=module.evaluate(config,rows,data,logits,baseline)
    assert report['field']['images']==1 and report['field']['macro_f1']==1
    assert report['field_low_support']['carrot']==1
    logits[1,22]=4
    assert module.evaluate(config,rows,data,logits,baseline)['field']['macro_f1']==0


def test_rolecell_sampler_discloses_field_only_and_preserves_class_cell_mass():
    config={'labels':['old','new'],'field_sources':['wild']}
    rows=[{'label':'old','source':'base','group':'one','role':'original','split':'train'},
          *[{'label':'old','source':'base','group':'many','role':'original','split':'train'} for _ in range(16)],
          {'label':'old','source':'wild','group':'field','role':'original','split':'train'},
          {'label':'new','source':'wild','group':'newfield','role':'original','split':'train'}]
    before=[dict(r) for r in rows]
    weights,policy=module.sampling(config,rows)
    assert rows==before
    assert sum(w for r,w in zip(rows,weights) if r['label']=='old')==pytest.approx(.5)
    assert sum(w for r,w in zip(rows,weights) if r['label']=='new')==pytest.approx(.5)
    assert policy['field_only_classes']==['new']
    assert policy['field_only_mass']==1.
    assert max(weights[:17])/min(weights[:17])<=4+1e-9
    assert policy['group_damping']['cell_fields']==['label','role']
    assert policy['policy']['source_quotas'] is False


def test_rolecell_sampler_does_not_grant_single_source_image_half_class_mass():
    config={'labels':['old'],'field_sources':['wild']}
    rows=[{'label':'old','source':'gbif-all','group':'main'+str(i),'split':'train'} for i in range(100)]
    rows.append({'label':'old','source':'gbif-cn','group':'tiny','split':'train'})
    weights,policy=module.sampling(config,rows)
    assert sum(weights)==pytest.approx(1.)
    assert weights[-1]==pytest.approx(1/101)
    assert max(weights)/min(weights)==pytest.approx(1.)
    assert policy['source_mass'][1]['expected_draws_per_epoch']==pytest.approx(1.)


def test_fit_delegates_only_to_shared_trainer_and_exposes_unqualified_head(tmp_path,monkeypatch):
    from ml.agrivision_ml import head_adaptation
    config,rows,_data,baseline=toy()
    config.update(output='run',fit={'epochs':20},resources={'affine':60,'retained':60},
                  inputs={'run/features/features.npz':'cache'})
    rows['train']=[dict(r,path=str(i),sha256=f'{i:064x}') for i,r in enumerate(rows['train'])]
    rng=np.random.default_rng(12)
    data={'train_x':rng.normal(size=(24,4)).astype(np.float32),'train_y':np.arange(24),
          'val_x':rng.normal(size=(3,4)).astype(np.float32),'val_y':np.array([0,20,14]),
          'parent_weight':np.zeros((16,4),np.float32),'parent_bias':np.zeros(16,np.float32)}
    monkeypatch.setattr(module,'cache',lambda *_:(data,baseline,{'source_identity':{'parent_labels':LABELS[:16]}}))
    called=[]
    def shared(*args,**kwargs):
        called.append(kwargs)
        bias=np.zeros(24);bias[23]=1.
        return {'weight':np.zeros((24,4)),'bias':bias,'labels':LABELS,'best_epoch':0,'history':[]}
    monkeypatch.setattr(head_adaptation,'fit_head',shared)
    for phase in ['affine','retained']:
        out=tmp_path/phase;out.mkdir();module.fit(tmp_path,config,rows,out,phase,lambda:None)
        result=module.load(out/'result.json')
        assert result['standard_bundle_exported'] is False
        assert result['status']=='no_eligible_candidate'
    assert [c['frozen_prefix'] for c in called]==[0,16]
    assert all(c['method']=='affine_ce' and c['epochs']==20 for c in called)


def selection_fixture(tmp_path,eligible=True):
    config={'output':'run','labels':LABELS,'selector':{'macro_floor':.9336030172320189},
            'parent_bundle':'parent','inputs':{'parent/weights.pt':'parent','run/features/features.npz':'cache'}}
    for arm in ['retained','affine']:
        out=tmp_path/'run'/arm;out.mkdir(parents=True)
        np.savez(out/'head.npz',weight=np.zeros((24,4)),bias=np.zeros(24))
        write(out/'result.json',{'arm':arm,'labels':LABELS,'feature_cache_sha256':'cache',
            'head_sha256':module.sha(out/'head.npz'),'selection':{'eligible':eligible,'field':{'macro_f1':.8}}})
    output=tmp_path/'run/select';output.mkdir()
    return config,output


def test_eligible_tie_locks_retained_and_noeligible_does_not_fallback(tmp_path):
    config,out=selection_fixture(tmp_path)
    module.select(tmp_path,config,out)
    assert module.load(out/'selection-lock.json')['selected_arm']=='retained'
    other=tmp_path/'none';other.mkdir();config,out=selection_fixture(other,False)
    module.select(other,config,out)
    assert not (out/'selection-lock.json').exists()
    assert module.load(out/'result.json')['selected_arm'] is None


def test_export_changes_only_crop_head_and_preserves_organ_flags(tmp_path,monkeypatch):
    import torch
    from torch import nn
    from ml.agrivision_ml import inference
    config,out=selection_fixture(tmp_path)
    parent=tmp_path/'parent';parent.mkdir()
    class Net(nn.Module):
        def __init__(self,classes):
            super().__init__();self.encoder=nn.Linear(4,4);self.head=nn.Linear(4,classes);self.organ_head=nn.Linear(4,3)
    state=Net(16).state_dict();torch.save(state,parent/'weights.pt');config['inputs']['parent/weights.pt']=module.sha(parent/'weights.pt')
    metadata={'labels':LABELS[:16],'architecture':'dinov2_vitb14_reg4',
              'organ_head':{'quality_gate_passed':False,'validated':False},'ood':{'stale':True}}
    write(parent/'metadata.json',metadata);original_meta=(parent/'metadata.json').read_bytes()
    # Make the retained artifact match the actual source prefix.
    w=np.zeros((24,4),np.float32);b=np.zeros(24,np.float32)
    w[:16],b[:16]=state['head.weight'].numpy(),state['head.bias'].numpy()
    np.savez(tmp_path/'run/retained/head.npz',weight=w,bias=b)
    result=module.load(tmp_path/'run/retained/result.json');result['head_sha256']=module.sha(tmp_path/'run/retained/head.npz')
    write(tmp_path/'run/retained/result.json',result)
    module.select(tmp_path,config,out)
    config.update(run_id='synthetic24',fit={},manifests={'train':{'sha256':'train'},'regression':{},'new_val':{}})
    class FakePredictor:
        def __init__(self,bundle,device):
            assert device=='cpu'
            self.model=Net(24)
            self.model.load_state_dict(torch.load(bundle/'weights.pt',map_location='cpu',weights_only=True),strict=True)
    monkeypatch.setattr(inference,'Predictor',FakePredictor)
    destination=tmp_path/'export';destination.mkdir()
    module.export(tmp_path,config,destination)
    target=destination/'bundle';saved=torch.load(target/'weights.pt',weights_only=True)
    for key,value in state.items():
        if key not in ['head.weight','head.bias']:assert torch.equal(saved[key],value)
    meta=module.load(target/'metadata.json')
    assert meta['labels']==LABELS and meta['organ_head']==metadata['organ_head']
    assert meta['development_ready'] is meta['validated'] is meta['field_verified'] is False
    assert 'ood' not in meta
    assert (parent/'metadata.json').read_bytes()==original_meta


def test_calibrated_export_drops_parent16_release_claims_and_records_real_training_counts(tmp_path,monkeypatch):
    import torch
    from torch import nn
    from ml.agrivision_ml import inference
    class Net(nn.Module):
        def __init__(self,classes):
            super().__init__();self.head=nn.Linear(4,classes);self.organ_head=nn.Linear(4,3)
    parent=tmp_path/'parent';parent.mkdir()
    state=Net(16).state_dict();torch.save(state,parent/'weights.pt')
    metadata={'labels':LABELS[:16],'organ_head':{'validated':False,'development_only':True},
              'internal_acceptance_passed':True,'preview_release':{'labels':16},'test_report':{'labels':16},
              'train_counts':{'wheat':999},'augmentation':'light'}
    write(parent/'metadata.json',metadata);original=(parent/'metadata.json').read_bytes()
    arm=tmp_path/'run/retained-calibrated';arm.mkdir(parents=True)
    w=np.zeros((24,4),np.float32);b=np.zeros(24,np.float32)
    w[:16],b[:16]=state['head.weight'].numpy(),state['head.bias'].numpy()
    np.savez(arm/'head.npz',weight=w,bias=b)
    matrix=np.zeros((24,24),int);matrix[18,18]=17
    calibration={'policy':module.CALIBRATION_POLICY,'delta':3.9,'selected_epoch':7,
                 'parent_correct_rows_sha256':'correct','raw_head_sha256':'raw','standard_export_dtype':'float32',
                 'seen_regression_calibration_not_independent_retention':True}
    write(arm/'result.json',{'selection':{'eligible':True,'field':{'support':[42]*24,'confusion_matrix':matrix.tolist()}},
                            'trained_epoch_selected':True,'suffix_bias_calibration':calibration})
    selection=tmp_path/'run/select-calibrated';selection.mkdir()
    write(selection/'selection-lock.json',{'selected_arm':'retained-calibrated','labels':LABELS,
        'parent_weights_sha256':module.sha(parent/'weights.pt'),
        'head':{'path':'run/retained-calibrated/head.npz','sha256':module.sha(arm/'head.npz')},
        'result':{'path':'run/retained-calibrated/result.json','sha256':module.sha(arm/'result.json')}})
    csv_file(tmp_path/'train.csv',[{'label':'wheat'},{'label':'apple'}])
    config={'output':'run','parent_bundle':'parent','selection_stage':'select-calibrated','run_id':'synthetic',
            'labels':LABELS,'fit':{},'selector':{},'inputs':{'parent/weights.pt':module.sha(parent/'weights.pt')},
            'manifests':{'train':{'path':'train.csv','sha256':'train'},'regression':{},'new_val':{}}}
    class FakePredictor:
        def __init__(self,bundle,device):
            self.model=Net(24)
            self.model.load_state_dict(torch.load(bundle/'weights.pt',weights_only=True),strict=True)
    monkeypatch.setattr(inference,'Predictor',FakePredictor)
    out=tmp_path/'export';out.mkdir();module.export(tmp_path,config,out)
    result=module.load(out/'bundle/metadata.json')
    assert not {'internal_acceptance_passed','preview_release','test_report'} & result.keys()
    assert result['train_counts']['wheat']==result['train_counts']['apple']==1
    assert result['train_counts']['okra']==0 and result['augmentation']=='none'
    assert any('17/42' in text for text in result['limitations'])
    assert result['organ_head']==metadata['organ_head'] and result['field_verified'] is False
    assert (parent/'metadata.json').read_bytes()==original


def test_cache_rejects_changed_raw_axis_receipt_before_array_load(tmp_path):
    config={'output':'run','parent_bundle':'parent','labels':LABELS,'inputs':{
        'parent/weights.pt':'weights','parent/metadata.json':'metadata'}}
    write(tmp_path/'run/features/receipt.json',{'parent_weights_sha256':'weights',
        'source_identity':{'parent_metadata_sha256':'metadata','target_labels':LABELS,
                           'feature_normalization':'l2','parent_tensors_unchanged':True}})
    with pytest.raises(ValueError,match='coordinates changed'):
        module.cache(tmp_path,config,{})


def test_cohort_locator_preserves_legacy_tuple_and_rejects_cross_role_physical_alias(tmp_path):
    labels=['old','new']
    first={'path':'Original/member.jpg','archive':'original.zip','member':'Original/member.jpg',
           'crop_box':'','label':'old','group':'old_capture','sha256':'1'*64,'split':'train','physical_component':'p1'}
    train=[first,dict(first,path='new.jpg',member='new.jpg',label='new',group='new_capture',sha256='2'*64,physical_component='p2')]
    regression=[dict(first,path='val.jpg',member='val.jpg',group='old_val',sha256='3'*64,split='val',physical_component='p3')]
    field=[dict(regression[0],path='field.jpg',member='field.jpg',group='field_val',sha256='4'*64,physical_component='p4')]
    config={'labels':labels,'manifests':{}}
    for name,rows in [('train',train),('regression',regression),('new_val',field)]:
        csv_file(tmp_path/(name+'.csv'),rows)
        config['manifests'][name]={'path':name+'.csv','count':len(rows)}
    result=module.cohorts(tmp_path,config)
    assert result['train'][0]==first
    field[0]['physical_component']='p1'
    csv_file(tmp_path/'new_val.csv',field)
    with pytest.raises(ValueError,match='crosses train and val'):
        module.cohorts(tmp_path,config)
    field[0]['physical_component']='p4';field[0]['sha256']='1'*64
    csv_file(tmp_path/'new_val.csv',field)
    with pytest.raises(ValueError,match='raw-SHA uniqueness'):
        module.cohorts(tmp_path,config)


def test_suffix_delta_uses_only_fixed_parent_correct_rows_and_preserves_all24_argmax():
    raw=np.zeros((4,24),np.float64)
    raw[0,0]=3;raw[0,20]=5  # Correct parent row requires2.001.
    raw[1,1]=3;raw[1,21]=100  # Originally wrong parent row must not inflate delta.
    raw[2,20]=7;raw[3,0]=2  # Newfield and safe negativegap are not calibration rows.
    original=raw.copy()
    delta,adjusted=module.calibrate_suffix_logits(raw,[0])
    assert delta==pytest.approx(2.001)
    np.testing.assert_array_equal(adjusted[:,:16],raw[:,:16])
    np.testing.assert_array_equal(raw,original)
    assert adjusted[0].argmax()==0
    assert adjusted[1].argmax()==21 and adjusted[2].argmax()==20
    delta,_=module.calibrate_suffix_logits(raw,[3])
    assert delta==.001


def test_calibrated_selection_rejects_epochzero_without_using_original_two_arms(tmp_path):
    config,out=selection_fixture(tmp_path)
    config.update(selection_arms=['retained-calibrated'],calibration_policy=module.CALIBRATION_POLICY,
                  parent_correct_rows='protected.json')
    config['inputs']['protected.json']='correct'
    target=tmp_path/'run/retained-calibrated';target.mkdir()
    np.savez(target/'head.npz',weight=np.zeros((24,4)),bias=np.zeros(24))
    write(target/'result.json',{'arm':'retained-calibrated','labels':LABELS,'best_epoch':0,
        'head_sha256':module.sha(target/'head.npz'),'feature_cache_sha256':'cache',
        'selection':{'eligible':True,'field':{'macro_f1':1.}},'trained_epoch_selected':False,
        'suffix_bias_calibration':{'policy':module.CALIBRATION_POLICY,'parent_correct_rows_sha256':'correct','selected_epoch':0}})
    # Original affine/retained files deliberately exist, but are not candidates.
    module.select(tmp_path,config,out)
    assert not (out/'selection-lock.json').exists()
    assert module.load(out/'result.json')['selected_arm'] is None


def test_calibrated_fit_delegates_twenty_epochs_and_returns_fp32_storable_calibrated_bias(tmp_path,monkeypatch):
    from ml.agrivision_ml import head_adaptation
    config,rows,_data,baseline=toy()
    config.update(output='run',parent_bundle='parent',calibration_policy=module.CALIBRATION_POLICY,
        parent_correct_rows='protected.json',fit={'epochs':20,'batch_size':8,'lr':.03,'weight_decay':.0001,
        'seed':42,'label_smoothing':0.,'grad_clip':1.},resources={'retained-calibrated':60},
        inputs={'parent/weights.pt':'parent','run/features/features.npz':'cache',
                'run/features/parent-baseline.json':'baseline'},manifests={'regression':{'sha256':'regression'}})
    rows['train']=[dict(r,path=str(i),sha256=f'{i:064x}') for i,r in enumerate(rows['train'])]
    x=np.eye(24,dtype=np.float32)
    pw=np.eye(24,dtype=np.float32)[:16]*2;pb=np.zeros(16,np.float32)
    val=x[[0,20,14]]
    data={'train_x':x,'train_y':np.arange(24),'val_x':val,'val_y':np.array([0,20,14]),
          'parent_weight':pw,'parent_bias':pb,'val_parent_logits':val@pw.T+pb}
    monkeypatch.setattr(module,'cache',lambda *_:(data,baseline,{'source_identity':{'parent_labels':LABELS[:16]}}))
    write(tmp_path/'protected.json',module.parent_correct_record(config,rows,data))
    config['inputs']['protected.json']=module.sha(tmp_path/'protected.json')
    shared=head_adaptation.fit_head;calls=[]
    def delegated(*args,**kwargs):
        calls.append(kwargs);return shared(*args,**kwargs)
    monkeypatch.setattr(head_adaptation,'fit_head',delegated)
    out=tmp_path/'calibrated';out.mkdir()
    module.fit(tmp_path,config,rows,out,'retained-calibrated',lambda:None)
    result=module.load(out/'result.json');calibration=result['suffix_bias_calibration']
    assert len(calls)==1 and calls[0]['frozen_prefix']==16
    assert result['epochs_completed']==20 and len(calibration['callback_history'])==21
    assert result['best_epoch']>0 and result['selection']['eligible']
    assert calibration['selected_epoch']==result['best_epoch']
    raw=np.load(out/'raw-head.npz');saved=np.load(out/'head.npz')
    np.testing.assert_array_equal(saved['weight'][:16].astype(np.float32).view(np.uint8),pw.view(np.uint8))
    np.testing.assert_array_equal(saved['bias'][:16].astype(np.float32).view(np.uint8),pb.view(np.uint8))
    np.testing.assert_array_equal(saved['bias'][16:],(raw['bias'][16:]-calibration['delta']).astype(np.float32).astype(np.float64))
