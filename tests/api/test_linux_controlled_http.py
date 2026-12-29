"""Synthetic native-interface tests. Kernel and genuine-model receipts are separate."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np
import pytest

from app.application import create_app
from app.config import Settings
from app.field_trial import CONSENT_VERSION
from app.verified_http import VerifiedHTTPRuntime
from app import linux_verified_generation as linux
from ml.agrivision_ml import inference

ROOT=Path(__file__).resolve().parents[2]

def pins(root):
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}

def package(root,kind,version='synthetic-v1'):
    folder=root/kind;folder.mkdir(parents=True,exist_ok=True)
    crop=kind=='crop-identification'
    labels=['cucumber','tomato'] if crop else ['cucumber_anthracnose','healthy']
    metadata={'task':'crop_identification' if crop else 'disease_classification',
        'crop':None if crop else 'cucumber','labels':labels,'label_names':dict(zip(labels,labels)),
        'architecture':'mobilenet_v3_small','input_size':64,'version':version,'organ':'leaf',
        'validated':True,'development_only':False,'threshold':.7,'margin':.1,'temperature':1.}
    (folder/'metadata.json').write_text(json.dumps(metadata),encoding='utf8')
    (folder/'weights.pt').write_bytes(b'synthetic-'+kind.encode())

def image():
    out=BytesIO();Image.fromarray(np.random.default_rng(88).integers(25,230,(260,300,3),dtype=np.uint8)).save(out,'PNG')
    return ('synthetic.png',out.getvalue(),'image/png')

@pytest.fixture
def system(tmp_path,monkeypatch,admin_hash,request):
    calls={'m2':0,'expert':0,'seals':[],'hold':None}
    class Guard:
        valid=True
        def close(self):self.valid=False
    monkeypatch.setattr(VerifiedHTTPRuntime,'_new_guard',lambda *_:Guard())
    monkeypatch.setattr(linux,'sys',SimpleNamespace(platform='linux'))
    class Watch:
        def __init__(self,paths):pass
        def check(self):pass
        def close(self):pass
    monkeypatch.setattr(linux,'LinuxSourceWatch',Watch)
    class Seal:
        def __init__(self,stream,expected,**kwargs):
            self.data=stream.read();self.closed=False
            if sha256(self.data).hexdigest()!=expected:raise ValueError('Synthetic pin mismatch')
            calls['seals'].append(self)
        def load_once(self,callback):
            try:return callback(BytesIO(self.data))
            finally:self.close()
        def close(self):self.closed=True;self.data=None
    monkeypatch.setattr(linux,'SealedArtifact',Seal)
    class Predictor:
        def __init__(self,metadata):self.metadata=metadata
        @classmethod
        def from_verified_stream(cls,content,stream,*args,**kwargs):
            assert stream.read().startswith(b'synthetic-')
            return cls(json.loads(content))
        def predict_context(self,_):
            calls['m2']+=1
            return {'candidates':[{'id':'cucumber','name':'cucumber','score':.95},
                {'id':'tomato','name':'tomato','score':.05}], 'organ':'unknown',
                'organ_status':'unavailable','organ_source':'unavailable','organ_score':None,'organ_candidates':[]}
        def predict(self,_):
            calls['expert']+=1
            if calls['hold']:calls['hold']()
            return [{'id':'cucumber_anthracnose','name':'synthetic disease','score':.95},
                    {'id':'healthy','name':'healthy','score':.05}]
    monkeypatch.setattr(inference,'Predictor',Predictor)
    settings=Settings(root=ROOT,runtime=tmp_path/'runtime',models=tmp_path/'models',device='cpu',
        serve_web=False,admin_password_hash=admin_hash,recognition_concurrency=1,
        admin_field_trial_enabled=True,admin_field_trial_admin_ids=('dev-admin',),admin_field_trial_hosts=('admin.test',),
        recognition_per_minute=10000)
    for kind in ('crop-identification','cucumber'):package(settings.models,kind)
    app=create_app(settings)
    runtime=VerifiedHTTPRuntime(app,settings,trusted_control=True,worker_count=1,
        platform_backend='linux-sealed',model_reuse=True,
        reuse_observations=getattr(request,'param',{}).get('observe',True))
    generation=runtime.build(settings.models,pins(settings.models));runtime.publish(generation)
    with TestClient(app,base_url='https://admin.test') as client:
        login=client.post('/api/auth/login',json={'username':'admin','password':'test-account'})
        assert login.status_code==200
        token=login.json()['access_token'];client.headers['Authorization']='Bearer '+token
        yield SimpleNamespace(app=app,runtime=runtime,generation=generation,client=client,
            settings=settings,calls=calls,token=token)
    runtime.close()

def upload(s):
    response=s.client.post('/api/cases',files={'file':image()},data={'retention_consent':CONSENT_VERSION})
    assert response.status_code==201,response.text
    return response.json()

def confirm(s,record,**changes):
    body={'crop':'cucumber','leaf_confirmed':True,'expected_request_id':record['versions'][-1]['request_id']}
    body.update(changes)
    return s.client.post(f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop",json=body)

def durable(s,record):
    return s.app.state.store.persistent.get('u_dev-admin',record['id'])

def prediction_count(s):
    with s.app.state.field_trial.connection() as db:return db.execute('SELECT COUNT(*) FROM trial_predictions').fetchone()[0]


def test_request_boundary_does_not_inherit_closed_transaction(system):
    from app.request_transaction import CURRENT,StagedDatabase
    from app.verified_generation import CURRENT as generation_current
    from app.verified_http import ACTIVE,REQUEST
    s=system;stale=StagedDatabase(s.app.state.store.persistent);stale.close()
    variables=(CURRENT,generation_current,ACTIVE,REQUEST)
    values=(stale,SimpleNamespace(closed=True),s.runtime,{'invalid_previous_request':True})
    tokens=[variable.set(value) for variable,value in zip(variables,values)]
    try:
        record=upload(s)
        result=confirm(s,record)
        assert result.status_code==200
        assert result.json()['versions'][-1]['expert_called'] is True
        assert CURRENT.get() is stale  # Boundary restores its caller, never mutates it.
    finally:
        for variable,token in reversed(list(zip(variables,tokens))):variable.reset(token)

def test_scoped_once_observation_and_no_resident_raw_weights(system):
    s=system;record=upload(s);result=confirm(s,record)
    assert result.status_code==200,result.text
    assert s.calls['m2']==1 and s.calls['expert']==1
    assert s.generation.components[1].cache_hits==1
    assert s.runtime.metrics['full_bundle_reads']==0
    assert s.generation.lease.stats['full_hashes']==4
    assert not s.generation.sealed and all(x.closed for x in s.calls['seals'])
    assert all(read.weights_content is None for read in s.generation.reads.values())
    assert prediction_count(s)==2
    assert result.json()['experimental'] is True and result.json()['field_verified'] is False

def test_same_pixels_new_image_has_no_cross_image_hit(system):
    s=system;first=upload(s);second=upload(s)
    assert s.calls['m2']==2
    assert confirm(s,first).status_code==200
    assert s.calls['m2']==2 and s.calls['expert']==1
    assert durable(s,second)['status']==second['status']

def test_same_owner_new_session_cannot_hit_old_session_observation(system):
    s=system;record=upload(s)
    login=s.client.post('/api/auth/login',json={'username':'admin','password':'test-account'})
    s.client.headers['Authorization']='Bearer '+login.json()['access_token']
    assert confirm(s,record).status_code==200
    assert s.calls['m2']==2 and s.calls['expert']==1

def test_changed_current_image_quality_stops_before_observation_or_expert(system):
    s=system;record=upload(s)
    path=s.settings.runtime/'images'/record['id']/(record['images'][0]['id']+'.jpg')
    Image.new('RGB',(256,256),(128,128,128)).save(path,'JPEG')
    result=confirm(s,record)
    assert result.status_code==200,result.text
    assert result.json()['status']=='needs_retake'
    assert s.calls['m2']==1 and s.calls['expert']==0

@pytest.mark.parametrize('withdraw',['package','session'])
def test_revoke_before_commit_never_archives_or_returns_old_prediction(system,withdraw):
    s=system;record=upload(s);before=durable(s,record);count=prediction_count(s)
    entered,finish=Event(),Event()
    s.calls['hold']=lambda:(entered.set(),finish.wait(8))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(confirm,s,record)
        assert entered.wait(8)
        if withdraw=='package':s.runtime.stop('cucumber')
        else:s.app.state.auth.logout(s.token)
        finish.set();response=future.result(timeout=10)
    assert response.status_code==(409 if withdraw=='package' else 401),response.text
    assert 'candidates' not in response.json()
    assert durable(s,record)==before and prediction_count(s)==count
    if withdraw=='package':
        with pytest.raises(ValueError,match='Revoked|disabled'):s.runtime.rollback(s.generation)

def test_optional_bad_preparation_preserves_valid_current_generation(system):
    s=system
    with pytest.raises(RuntimeError,match='Retire'):
        s.runtime.prepare_and_publish(lambda:s.runtime.build(s.settings.models.parent/'new',{}))
    assert s.runtime.manager.active is s.generation and not s.generation.revoked.is_set()

def test_required_bad_preparation_fails_closed_and_releases_old_models(system):
    s=system;record=upload(s)
    with pytest.raises(ValueError):
        s.runtime.prepare_and_publish(lambda:s.runtime.build(s.settings.models,{'bad':'x'}),
            required=True,expected_identity='0'*64)
    assert s.runtime.manager.active is None and s.generation.closed
    assert confirm(s,record).status_code==503

def test_same_mtime_source_replacement_is_not_silently_used(system):
    s=system;record=upload(s);path=s.settings.models/'cucumber'/'weights.pt'
    import os
    stamp=path.stat();original=path.read_bytes()
    # Preserve the original synthetic fixture; replace with a distinct inode.
    # Actual Linux in-place writes are separately covered by the kernel probe.
    path.rename(s.settings.models.parent/'retained-original-synthetic-weights.bin')
    path.write_bytes(b'X'*len(original));os.utime(path,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
    response=confirm(s,record)
    assert response.status_code==409,response.text
    assert s.calls['expert']==0

@pytest.mark.parametrize('system',[{'observe':False}],indirect=True)
def test_model_only_reuse_does_not_skip_a_crop_forward(system):
    s=system;record=upload(s);response=confirm(s,record)
    assert response.status_code==200,response.text
    assert s.calls['m2']==2 and s.calls['expert']==1
    assert s.runtime.metrics['full_bundle_reads']==0

def test_anonymous_and_member_cannot_consume_cached_observation(system):
    s=system;record=upload(s);headers=dict(s.client.headers)
    s.client.headers.pop('Authorization')
    assert confirm(s,record).status_code==401
    assert s.calls['m2']==1 and s.calls['expert']==0
    s.client.headers.update(headers)

def test_model_reuse_remains_off_without_explicit_feature_flag(system):
    # Constructor defaults are independent of trusted-control qualification.
    import inspect
    assert inspect.signature(VerifiedHTTPRuntime).parameters['model_reuse'].default is None
    assert inspect.signature(VerifiedHTTPRuntime).parameters['reuse_observations'].default is None


def test_commit_wins_before_revoke_and_stored_prediction_is_retained(system,monkeypatch):
    from app.request_transaction import StagedDatabase
    import time
    s=system;record=upload(s);entered,finish=Event(),Event()
    original=StagedDatabase._commit
    def held(transaction,db):
        entered.set();assert finish.wait(8)
        return original(transaction,db)
    monkeypatch.setattr(StagedDatabase,'_commit',held)
    with ThreadPoolExecutor(max_workers=2) as pool:
        response_future=pool.submit(confirm,s,record)
        assert entered.wait(8)
        revoke_future=pool.submit(s.runtime.stop,'cucumber')
        time.sleep(.03)
        assert not revoke_future.done()
        finish.set();response=response_future.result(timeout=10);revoke_future.result(timeout=10)
    assert response.status_code==200,response.text
    assert durable(s,record)['disease_id']=='cucumber_anthracnose'
    assert prediction_count(s)==2


def test_collection_finalizer_failure_does_not_compensate_committed_case(system,monkeypatch):
    s=system;record=upload(s);normal=s.app.state.field_trial.save_predictions
    def fail_after_commit(owner,case):
        from app.request_transaction import CURRENT
        if CURRENT.get() is None:raise RuntimeError('synthetic archive unavailable')
        return normal(owner,case)
    monkeypatch.setattr(s.app.state.field_trial,'save_predictions',fail_after_commit)
    response=confirm(s,record)
    assert response.status_code==503,response.text
    assert response.json()['detail']['case_persisted'] is True
    assert response.json()['detail']['collection_archive_pending'] is True
    assert durable(s,record)['disease_id']=='cucumber_anthracnose'
    assert (s.settings.runtime/'originals'/record['id']/(record['images'][0]['id']+'.bin')).exists()


def test_stop_during_required_preparation_cannot_reactivate_new_version(system):
    s=system;ready,finish=Event(),Event();candidate=[]
    target=s.settings.models.parent/'next'
    for kind in ('crop-identification','cucumber'):package(target,kind,'synthetic-v2')
    next_pins=pins(target)
    identity=sha256(json.dumps({'scope':s.runtime.manager.scope,'pins':next_pins},sort_keys=True).encode()).hexdigest()
    def build():
        value=s.runtime.build(target,next_pins);candidate.append(value);ready.set();assert finish.wait(8)
        return value
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(s.runtime.prepare_and_publish,build,required=True,expected_identity=identity)
        assert ready.wait(8)
        s.runtime.stop('cucumber');finish.set()
        with pytest.raises(RuntimeError,match='Control changed'):future.result(timeout=10)
    assert s.runtime.manager.active is None and candidate[0].closed
    assert 'cucumber' in s.runtime.disabled


def test_legal_version_upgrade_and_rollback_revalidate_current_authority(system):
    s=system;target=s.settings.models.parent/'next'
    for kind in ('crop-identification','cucumber'):package(target,kind,'synthetic-v2')
    next_pins=pins(target)
    identity=sha256(json.dumps({'scope':s.runtime.manager.scope,'pins':next_pins},sort_keys=True).encode()).hexdigest()
    new=s.runtime.prepare_and_publish(lambda:s.runtime.build(target,next_pins),required=True,expected_identity=identity)
    assert s.runtime.manager.active is new and s.generation.closed
    assert new.components[0].metadata('cucumber')['version']=='synthetic-v2'
    restored=s.runtime.rollback(s.generation)
    assert restored is not s.generation and restored.identity==s.generation.identity
    assert s.runtime.manager.active is restored and new.closed
    s.runtime.stop('cucumber')
    with pytest.raises(ValueError,match='Revoked|disabled'):s.runtime.rollback(new)


@pytest.mark.parametrize('qualification',[{'trusted_control':False,'worker_count':1},
                                         {'trusted_control':True,'worker_count':2}])
def test_untrusted_or_multiple_workers_never_enable_reuse(system,qualification):
    s=system;s.runtime.close()
    app=create_app(s.settings)
    runtime=VerifiedHTTPRuntime(app,s.settings,platform_backend='linux-sealed',
        model_reuse=True,reuse_observations=True,**qualification)
    try:
        assert runtime.enabled is False and not runtime.guard.valid
        with app.state.field_trial.context():
            assert app.state.registry.metadata('cucumber')['version']=='synthetic-v1'
        assert runtime.manager.active is None
    finally:runtime.close()


def test_foreign_candidate_and_cross_runtime_binding_are_rejected(system):
    s=system
    with pytest.raises(ValueError,match='not prepared'):
        s.runtime.publish(SimpleNamespace())
    assert s.runtime.manager.active is s.generation
    with s.app.state.field_trial.context():
        with pytest.raises(ValueError,match='cross'):
            with s.app.state.field_trial.bind_models(replace(s.settings,runtime=s.settings.runtime.parent/'other')):pass


def test_new_generation_cannot_reuse_previous_crop_observation(system):
    s=system;record=upload(s);target=s.settings.models.parent/'next'
    for kind in ('crop-identification','cucumber'):package(target,kind,'synthetic-v2')
    next_pins=pins(target)
    identity=sha256(json.dumps({'scope':s.runtime.manager.scope,'pins':next_pins},sort_keys=True).encode()).hexdigest()
    generation=s.runtime.prepare_and_publish(lambda:s.runtime.build(target,next_pins),required=True,expected_identity=identity)
    response=confirm(s,record)
    assert response.status_code==200,response.text
    assert s.calls['m2']==2 and s.calls['expert']==1
    assert response.json()['model_version']=='synthetic-v2'
    assert generation.components[1].cache_hits==0
