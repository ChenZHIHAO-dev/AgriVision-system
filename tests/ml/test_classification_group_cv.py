import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from scripts import classification_group_cv as cv

def records(classes=4,groups=20):
    return [{'path':f'{c}/{g}.jpg','label':str(c),'group':f'g{c}-{g}',
             'sha256':f's{c}-{g}','source_sha256':f'raw{c}-{g}',
             'component':f'component{c}-{g}','split':'train'}
            for c in range(classes) for g in range(groups)]

def test_metadata_final_transitive_closure_prepared_original_and_group():
    r=records(2,3);r[-1]['split']='test'
    sources=[{**x,'source_sha256':'raw-'+x['sha256']} for x in r]
    keep,excluded=cv.component_allowlist(r,sources,[('raw-'+r[0]['sha256'],'middle'),('middle',r[-1]['sha256'])])
    assert len(excluded)==1 and excluded[0]['path']==r[0]['path']
    assert all(x['split']!='test' for x in keep)
    r[1]['group']=r[-1]['group'];sources[1]['group']=r[-1]['group']
    _,excluded=cv.component_allowlist(r,sources)
    assert excluded[0]['path']==r[1]['path']
    with pytest.raises(ValueError,match='Unresolved'):
        cv.component_allowlist(r,sources,unresolved=[['a','b']])

def test_complete_nested_five_by_three_partitions_with_class_coverage():
    rows=records();folds=cv.nested_folds(rows,['0','1','2','3'])
    assert len(folds)==5 and all(len(f['inner'])==3 for f in folds)
    assert sorted(i for f in folds for i in f['outer_holdout'])==list(range(len(rows)))
    assert folds==cv.nested_folds(rows,['0','1','2','3'])
    for f in folds:
        assert sorted(i for p in f['inner'] for i in p['holdout'])==sorted(f['outer_train'])
        for p in f['inner']:
            assert set(p['train'])|set(p['holdout'])==set(f['outer_train'])
            cv.assert_partition(rows,p['train'],p['holdout'],['0','1','2','3'])

def test_fold_local_weights_class_group_balance_sum_n_and_view_scale():
    rows=records(2,2)+[dict(records(2,2)[0],path='repeat.jpg')]
    indices=list(range(len(rows)));a=cv.loss_weights(rows,indices,1);b=cv.loss_weights(rows,indices,2)
    assert a.sum()==pytest.approx(len(rows)) and b.sum()==pytest.approx(len(rows))
    assert np.allclose(b.reshape(-1,2).sum(1),a)
    assert sum(a[i] for i,r in enumerate(rows) if r['label']=='0')==pytest.approx(len(rows)/2)
    rows.append({'label':'new-holdout-only','group':'ignored'})
    assert np.array_equal(a,cv.loss_weights(rows,indices,1))
    assert cv.loss_weights(rows,[0,2],1).tolist()==[1.,1.]

def test_tie_clean_then_lower_c_and_nonconvergence_excluded():
    choices=[{'C':c,'views':v,'converged':True,'mean_macro_f1':.8} for c in (.1,1,10) for v in (1,2)]
    assert cv.choose(choices)['C']==.1 and cv.choose(choices)['views']==1
    with pytest.raises(RuntimeError):cv.choose([{**x,'converged':False} for x in choices])

def fake_recipe():
    rows=records(2,2)
    for i,r in enumerate(rows):r['source_sha256']=f'{i:064x}'
    return {'crops':{'maize':{'rows':rows}},'encoders':{'convnext_tiny':{'sha256':'fixed'}},'augmentation_sha256':'augmentation'}

def test_cache_identity_refuses_row_or_encoder_or_recipe_changes(tmp_path):
    recipe=fake_recipe();array=np.ones((4,2,3),dtype='float32')
    with (tmp_path/'features.npy').open('xb') as f:np.save(f,array)
    meta={'identity':cv.cache_identity(recipe,'maize','convnext_tiny'),'features_sha256':cv.sha(tmp_path/'features.npy')}
    cv.write(tmp_path/'identity.json',meta)
    assert cv.verify_cache(recipe,'maize','convnext_tiny',tmp_path)[0].shape==(4,2,3)
    recipe['encoders']['convnext_tiny']['sha256']='changed'
    with pytest.raises(ValueError,match='identity'):cv.verify_cache(recipe,'maize','convnext_tiny',tmp_path)

def test_raw_seed_and_encoder_pair_inputs_exact():
    from PIL import Image
    im=Image.new('RGB',(37,19),(30,80,130))
    a=cv.paired_input(im,'a'*64);b=cv.paired_input(im,'a'*64)
    assert np.array_equal(a.numpy(),b.numpy())
    assert a.shape==(2,3,320,320) and cv.view_seed('a'*64)==cv.view_seed('a'*64)

def test_cpu_stage_module_import_does_not_import_torch_or_cuda():
    result=subprocess.run([sys.executable,'-c',
       "import sys;from scripts import classification_group_cv;assert 'torch' not in sys.modules;assert 'torchvision' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_cpu_real_head_fit_and_json_log_do_not_import_torch():
    result=subprocess.run([sys.executable,'-c',
       "import json,sys,numpy as np;from scripts import classification_group_cv as c;"
       "rows=[{'label':str(i//4),'group':str(i)} for i in range(16)];"
       "x=np.repeat(np.eye(4).repeat(4,axis=0)[:,None,:],2,axis=1);"
       "m,ok,w=c.fit_one(x,rows,list(range(16)),list('0123'),1.,2);"
       "assert ok;json.dumps({'converged':ok,'warnings':w});"
       "assert 'torch' not in sys.modules;assert 'torchvision' not in sys.modules"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr

def test_tiny_cpu_lr_uses_only_fit_indices_and_no_extra_class_weight():
    rows=records(4,4);labels=['0','1','2','3'];array=np.zeros((16,2,4))
    for i,r in enumerate(rows):array[i,:,int(r['label'])]=1
    indices=[i for i in range(16) if i%4<3]
    model,converged,_=cv.fit_one(array,rows,indices,labels,1.,2)
    assert converged and model.class_weight is None and model.max_iter==2000
    assert type(converged) is bool
    assert json.loads(json.dumps({'converged':converged}))['converged'] is True
    assert np.array_equal(model.predict(array[:,0]),np.array([int(r['label']) for r in rows]))


def test_changed_cpu_code_needs_bound_review_and_never_unlocks_features(tmp_path,monkeypatch):
    monkeypatch.setattr(cv,'ROOT',tmp_path)
    recipe={'code_sha256':'old-feature-code'};plan=tmp_path/'plan.json'
    cv.write(plan,recipe)
    conditions={}
    with pytest.raises(ValueError,match='amendment'):
        cv.check_execution_code(recipe,'fit',conditions,plan)
    review=tmp_path/'review.json'
    cv.write(review,{'execute_cpu_retry_allowed':True,'cpu_code_sha256':cv.sha(cv.__file__),
        'feature_plan_sha256':cv.sha(plan)})
    conditions['cpu_serialization_amendment']={'cpu_code_sha256':cv.sha(cv.__file__),
        'feature_code_sha256':recipe['code_sha256'],'feature_plan_sha256':cv.sha(plan),
        'review_path':str(review),'review_sha256':cv.sha(review)}
    cv.check_execution_code(recipe,'fit',conditions,plan)
    with pytest.raises(ValueError,match='amendment'):
        cv.check_execution_code(recipe,'features',conditions,plan)
    conditions['cpu_serialization_amendment']['feature_plan_sha256']='wrong'
    with pytest.raises(ValueError,match='amendment'):
        cv.check_execution_code(recipe,'fit',conditions,plan)

def test_scope_and_budget_guards():
    with pytest.raises(ValueError):cv.contained(Path('/root'), '../outside')
    recipe={'proposal_sha256':cv.PROPOSAL,'judgment_sha256':'judge'}
    conditions={'proposal_sha256':cv.PROPOSAL,'judgment_sha256':'judge',**{f'G{i}':True for i in range(1,7)}}
    ledger={'limit_seconds':7200,'active_gpu_track':'cv_features','proposal_sha256':cv.PROPOSAL,'judgment_sha256':'judge'}
    cv.require_conditions(recipe,conditions,ledger)
    with pytest.raises(ValueError):cv.require_conditions(recipe,{**conditions,'G2':False},ledger)
