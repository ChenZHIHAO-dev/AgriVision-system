"""Synthetic capability, lifecycle and resident-bound regressions; no quality claims."""
from concurrent.futures import ThreadPoolExecutor
import gc,importlib.util,json,os,weakref
from pathlib import Path
from threading import Event
import pytest

root=Path(os.environ.get('AGRIVISION_TEST_BASE',Path(__file__).resolve().parents[2]))
spec=importlib.util.spec_from_file_location('_bounded_original_fixture',root/'tests/api/test_linux_controlled_http.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

@pytest.fixture
def admin_hash():
    from app.auth import hash_admin_password
    return hash_admin_password('test-account')

@pytest.fixture
def catalog(tmp_path,monkeypatch,admin_hash,request):
    from app.verified_http import VerifiedHTTPRuntime
    package=old.package
    def all_packages(model_root,kind,*args,**kwargs):
        package(model_root,kind,*args,**kwargs)
        if kind=='cucumber':
            for crop in ('tomato','maize','peanut','wheat'):
                package(model_root,crop,version='synthetic-'+crop)
                path=model_root/crop/'metadata.json';metadata=json.loads(path.read_text())
                metadata.update(crop=crop,labels=[crop+'_synthetic','healthy'])
                metadata['label_names']={label:label for label in metadata['labels']}
                path.write_text(json.dumps(metadata))
    class CatalogRuntime(VerifiedHTTPRuntime):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs,bounded_experts=True)
    monkeypatch.setattr(old,'package',all_packages)
    monkeypatch.setattr(old,'VerifiedHTTPRuntime',CatalogRuntime)
    stream=old.system.__wrapped__(tmp_path,monkeypatch,admin_hash,request)
    s=next(stream)
    from ml.agrivision_ml import inference
    predict=inference.Predictor.predict
    def matching(self,image):
        predict(self,image)
        return [{'id':label,'name':label,'score':score} for label,score in zip(self.metadata['labels'],(.95,.05))]
    monkeypatch.setattr(inference.Predictor,'predict',matching)
    try:yield s
    finally:
        try:next(stream)
        except StopIteration:pass

def confirm(s,record,crop):return old.confirm(s,record,crop=crop)

def test_five_metadata_ready_without_loading_five_experts(catalog):
    s=catalog
    assert len(s.calls['seals'])==1 and s.generation.components[0].cache=={}
    response=s.client.get('/api/meta');assert response.status_code==200,response.text
    rows={row['crop']:row for row in response.json()['models']}
    assert all(rows[crop]['ready'] for crop in ('tomato','cucumber','maize','peanut','wheat'))
    assert s.calls['m2']==s.calls['expert']==0 and len(s.calls['seals'])==1
    assert not s.generation.sealed
    assert all(row.weights_content is None for row in s.generation.reads.values())

def test_five_experts_alternating_reach_native_predictions_with_one_resident(catalog):
    s=catalog;previous=None
    for crop in ('cucumber','tomato','maize','peanut','wheat','cucumber'):
        record=old.upload(s);response=confirm(s,record,crop)
        assert response.status_code==200,response.text
        result=response.json();assert result['versions'][-1]['expert_called'] is True,result
        assert result['routing']['crop_id']==crop
        assert result['candidates'][0]['id'].startswith(crop+'_')
        assert result['experimental'] is True and result['field_verified'] is False
        cache=s.generation.components[0].cache
        assert set(cache)=={crop}
        gc.collect()
        if previous is not None:assert previous() is None
        previous=weakref.ref(cache[crop][1])
        assert not s.generation.sealed
    assert s.calls['m2']==6 and s.calls['expert']==6
    assert len(s.calls['seals'])==7
    assert s.runtime.metrics['full_bundle_reads']==0

def test_same_crop_warm_pairs_keep_models_and_once_m2_observation(catalog):
    s=catalog
    for _ in range(2):
        record=old.upload(s);assert confirm(s,record,'cucumber').status_code==200
    assert s.calls['m2']==2 and s.calls['expert']==2
    assert len(s.calls['seals'])==2
    assert s.generation.components[1].cache_hits==2
    assert s.runtime.metrics['full_bundle_reads']==0

def test_nonresident_source_change_fails_closed_before_prediction(catalog):
    s=catalog;record=old.upload(s);before=old.durable(s,record)
    path=s.settings.models/'wheat/weights.pt';data=path.read_bytes()
    path.write_bytes(bytes([data[0]^1])+data[1:])
    response=confirm(s,record,'wheat')
    assert response.status_code==409,response.text
    assert s.calls['expert']==0 and old.durable(s,record)==before
    assert s.runtime.manager.active is None

def test_unselected_revocation_and_unpinned_expert_cannot_fallback(catalog):
    s=catalog
    with pytest.raises(ValueError,match='outside'):s.generation.ensure_expert('radish','cpu')
    s.runtime.stop('wheat')
    assert s.runtime.manager.active is None
    assert s.client.get('/api/health').status_code==200
    response=s.client.post('/api/cases',files={'file':old.image()})
    assert response.status_code==503
    with pytest.raises(ValueError,match='disabled|Revoked'):s.runtime.rollback(s.generation)

def test_cold_load_failure_never_returns_previous_expert_prediction(catalog,monkeypatch):
    s=catalog;record=old.upload(s)
    assert confirm(s,record,'cucumber').status_code==200
    record=old.upload(s);before=old.durable(s,record)
    from ml.agrivision_ml import inference
    original=inference.Predictor.from_verified_stream
    def load(cls,content,*args,**kwargs):
        if json.loads(content)['crop']=='wheat':raise RuntimeError('synthetic load failure')
        return original(content,*args,**kwargs)
    monkeypatch.setattr(inference.Predictor,'from_verified_stream',classmethod(load))
    response=confirm(s,record,'wheat')
    assert response.status_code==409,response.text
    assert 'candidates' not in response.json() and old.durable(s,record)==before
    assert s.runtime.manager.active is None

def test_overlapping_inference_is_rejected_before_second_load(catalog):
    s=catalog;record=old.upload(s);entered,finish=Event(),Event()
    s.calls['hold']=lambda:(entered.set(),finish.wait(8))
    with ThreadPoolExecutor(max_workers=1) as pool:
        first=pool.submit(confirm,s,record,'cucumber');assert entered.wait(8)
        second=s.client.post('/api/cases',files={'file':old.image()})
        assert second.status_code==429,second.text
        finish.set();assert first.result(timeout=10).status_code==200
    assert s.calls['m2']==1 and s.calls['expert']==1

def test_anonymous_meta_does_not_gain_admin_scope_and_logout_survives_stop(catalog):
    s=catalog;headers=s.client.headers.copy();s.client.headers.pop('Authorization')
    meta=s.client.get('/api/meta');assert meta.status_code==200
    assert not meta.json()['admin_field_trial'].get('authorized')
    assert s.client.post('/api/cases',files={'file':old.image()}).status_code in {401,403}
    s.client.headers.update(headers);s.runtime.stop('wheat')
    assert s.client.post('/api/auth/logout').status_code==204

def test_extra_revoke_during_cold_load_prevents_result_and_case_commit(catalog,monkeypatch):
    s=catalog;record=old.upload(s);before=old.durable(s,record)
    entered,finish=Event(),Event()
    from ml.agrivision_ml import inference
    original=inference.Predictor.from_verified_stream
    def load(cls,content,*args,**kwargs):
        if json.loads(content)['crop']=='wheat':entered.set();finish.wait(8)
        return original(content,*args,**kwargs)
    monkeypatch.setattr(inference.Predictor,'from_verified_stream',classmethod(load))
    with ThreadPoolExecutor(max_workers=2) as pool:
        prediction=pool.submit(confirm,s,record,'wheat');assert entered.wait(8)
        stop=pool.submit(s.runtime.stop,'wheat')
        assert s.generation.revoked.wait(3)
        finish.set();stop.result(timeout=10)
        response=prediction.result(timeout=10)
    assert response.status_code==409,response.text
    assert old.durable(s,record)==before and 'candidates' not in response.json()

def test_extra_rollback_reloads_authorized_catalog_with_only_one_expert(catalog):
    s=catalog;record=old.upload(s);assert confirm(s,record,'cucumber').status_code==200
    replacement=s.runtime.rollback(s.generation)
    assert replacement is not s.generation and s.generation.closed
    assert replacement.components[0].cache=={}
    record=old.upload(s);response=confirm(s,record,'wheat')
    assert response.status_code==200,response.text
    assert set(replacement.components[0].cache)=={'wheat'}
    assert len(s.calls['seals'])==4

def test_extra_feedback_reopen_withdraw_after_expert_switch_preserves_original(catalog):
    import uuid
    s=catalog;record=old.upload(s);response=confirm(s,record,'cucumber')
    assert response.status_code==200
    case=response.json();versions=case['versions'];image_id=case['images'][0]['id']
    other=old.upload(s);assert confirm(s,other,'wheat').status_code==200
    latest=next(v for v in reversed(versions) if v['image_id']==image_id)
    route=f"/api/cases/{case['id']}/images/{image_id}/feedback"
    body={'submission_id':uuid.uuid4().hex,'expected_request_id':latest['request_id'],
        'expected_revision':0,'retain_consent':True,'crop':'cucumber','diagnosis':'uncertain','note':'synthetic'}
    saved=s.client.post(route,json=body);assert saved.status_code==200,saved.text
    assert s.client.get(f"/api/cases/{case['id']}").json()['versions']==versions
    body.update(submission_id=uuid.uuid4().hex,expected_revision=1,retain_consent=False,
        withdrawn=True,crop=None,diagnosis='uncertain',note='')
    withdrawn=s.client.post(route,json=body);assert withdrawn.status_code==200,withdrawn.text
    assert s.client.get(route).json()['feedback']['input']['withdrawn'] is True
    assert s.client.get(f"/api/cases/{case['id']}").json()['versions']==versions
