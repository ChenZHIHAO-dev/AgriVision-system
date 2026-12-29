"""Synthetic boundary checks; these do not prove a real expert inference."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.application import create_app
from app.config import Settings
from app.field_trial import CONSENT_VERSION
ROOT = Path(__file__).resolve().parents[2]


def photo():
    stream = BytesIO()
    Image.fromarray(np.random.default_rng(17).integers(30, 220, (260, 300, 3), dtype=np.uint8)).save(stream, 'PNG')
    return ('synthetic.png', stream.getvalue(), 'image/png')


@pytest.fixture
def admin_trial(tmp_path, admin_hash):
    settings = Settings(root=ROOT, runtime=tmp_path/'runtime', models=tmp_path/'models',
        serve_web=False, admin_password_hash=admin_hash, admin_field_trial_enabled=True,
        admin_field_trial_admin_ids=('dev-admin',), admin_field_trial_hosts=('admin.test',),
        recognition_concurrency=1)
    app = create_app(settings)
    recognition = {'status':'recognized', 'crop_id':'cucumber', 'model_version':'synthetic-m2',
        'candidates':[{'id':'cucumber','name':'黄瓜','score':.99}],
        'organ':'unknown','organ_status':'unavailable','organ_source':'unavailable'}
    app.state.crop_recognizer.predict = lambda _: recognition
    app.state.crop_recognizer.status = lambda: {'ready':True,'labels':['cucumber'], 'label_names':{'cucumber':'黄瓜'}}
    app.state.registry.metadata = lambda crop: ({'task':'disease_classification','organ':'leaf',
        'version':'synthetic-expert'} if crop=='cucumber' else None)
    calls=[]
    def predict(crop, path):
        calls.append(crop)
        return {'status':'identified','title':'synthetic result','model_version':'synthetic-expert',
                'candidates':[{'id':'cucumber_anthracnose','name':'synthetic','score':.9}], 'disease_id':None}
    app.state.registry.predict = predict
    with TestClient(app,base_url='https://admin.test') as client:
        login=client.post('/api/auth/login',json={'username':'admin','password':'test-account'})
        assert login.status_code==200
        headers={'Authorization':'Bearer '+login.json()['access_token']}
        yield app,client,headers,settings,recognition,calls


def upload(client, headers):
    result=client.post('/api/cases',headers=headers,files={'file':photo()},
        data={'retention_consent':CONSENT_VERSION})
    assert result.status_code==201,result.text
    return result.json()


def confirmation(client,headers,record,**extra):
    return client.post(f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/crop",
        headers=headers,json={'crop':'cucumber','expected_request_id':record['versions'][-1]['request_id'],**extra})


def test_native_admin_declaration_is_not_model_verification(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    record=upload(client,headers)
    assert calls==[]
    previous=record['versions'][0]
    confirmed=confirmation(client,headers,record,leaf_confirmed=True)
    assert confirmed.status_code==200,confirmed.text
    value=confirmed.json()
    assert calls==['cucumber']
    assert value['versions'][0]==previous
    assert value['experimental'] is True and value['field_verified'] is False
    routing=value['images'][0]['routing']
    assert routing['organ_source']=='user_confirmed' and routing['organ_verified'] is False
    assert routing['model_organ_status']=='unavailable'
    assert value['images'][0]['leaf_confirmation']['source']=='admin_declaration'
    assert value['images'][0]['leaf_confirmation']['declared_by']=='dev-admin'
    again=confirmation(client,headers,value,leaf_confirmed=True)
    assert again.status_code==200 and calls==['cucumber']


def test_unauthorized_and_missing_consent_precede_inference(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    assert client.post('/api/cases',content=b'bad multipart').status_code==401
    assert client.post('/api/cases',headers=headers,files={'file':photo()}).status_code==422
    member=app.state.auth.members.create('synthetic','synthetic','ZZ','not-a-phone')
    session=app.state.auth.member_login(member)
    bad={'Authorization':'Bearer '+session['access_token'],'Content-Type':'multipart/form-data; boundary=bad'}
    assert client.post('/api/cases',headers=bad,content=b'bad').status_code==403
    assert calls==[] and not (settings.runtime/'originals').exists()


@pytest.mark.parametrize('kind',['nonleaf','unknown','ood','unavailable'])
def test_manual_choice_does_not_hide_hard_stop(admin_trial,kind):
    app,client,headers,settings,recognition,calls=admin_trial
    if kind=='nonleaf':recognition.update(organ='whole_plant',organ_status='recognized',organ_source='model')
    elif kind=='unknown':recognition.update(status='uncertain',crop_id=None,candidates=[{'id':'unknown','name':'unknown','score':.99}])
    elif kind=='ood':recognition['ood']={'status':'calibrated','rejected':True}
    else:recognition.update(status='model_unavailable',crop_id=None)
    record=upload(client,headers)
    result=confirmation(client,headers,record,leaf_confirmed=True)
    assert result.status_code==(422 if kind=='nonleaf' else 200),result.text
    assert calls==[]
    if kind!='nonleaf':
        assert result.json()['images'][0]['routing'].get('crop_ood_skipped') is not True


def test_meta_is_explicit_and_legacy_manual_trial_is_not_opened(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    meta=client.get('/api/meta',headers=headers).json()
    assert meta['admin_field_trial']['authorized'] is True
    assert meta['admin_field_trial']['leaf_declaration_allowed'] is True
    assert meta['admin_field_trial']['crops']==[{'crop':'cucumber','name':'黄瓜',
        'version':'synthetic-expert','organ':'leaf','declaration_source':'admin_declaration',
        'model_organ_verified':False}]
    anonymous=client.get('/api/meta').json()['admin_field_trial']
    assert anonymous['authorized'] is False and anonymous['crops']==[]
    assert anonymous['leaf_declaration_allowed'] is False
    assert meta['field_trial']['field_verified'] is False
    record=upload(client,headers)
    assert confirmation(client,headers,record,manual_trial=True,leaf_confirmed=True).status_code==403
    route=f"/api/cases/{record['id']}/vision"
    assert client.post(route,headers=headers,json={'image_id':record['images'][0]['id'],'allow_external':False}).status_code==403
    assert calls==[]


def test_scope_configuration_fails_closed(tmp_path,admin_hash):
    settings=Settings(root=ROOT,runtime=tmp_path/'runtime',models=tmp_path/'models',
        serve_web=False,admin_password_hash=admin_hash,admin_field_trial_enabled=True,
        admin_field_trial_admin_ids=('dev-admin',),admin_field_trial_hosts=('admin.test',),recognition_concurrency=1)
    for change in ({'field_trial_enabled':True},{'allow_owner_local_trial':True},
                   {'admin_field_trial_admin_ids':('someone',)},{'recognition_concurrency':2}):
        with pytest.raises(ValueError):create_app(replace(settings,**change))


def test_default_off_keeps_native_account_without_collection_database(tmp_path,admin_hash):
    settings=Settings(root=ROOT,runtime=tmp_path/'runtime',models=tmp_path/'models',
        serve_web=False,admin_password_hash=admin_hash)
    assert settings.admin_field_trial_enabled is False
    with TestClient(create_app(settings)) as client:
        login=client.post('/api/auth/login',json={'username':'admin','password':'test-account'})
        assert login.status_code==200
        meta=client.get('/api/meta',headers={'Authorization':'Bearer '+login.json()['access_token']}).json()
        assert meta['field_trial']['enabled'] is False
        assert meta['admin_field_trial']=={'schema_version':1,'enabled':False,'authorized':False,
            'leaf_declaration_allowed':False,'crops':[],'scope':'authenticated-admin-field-trial'}
    assert not (settings.runtime/'field-trial.sqlite3').exists()


def test_empty_native_expert_list_does_not_grant_declaration(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    app.state.registry.metadata=lambda _:None
    meta=client.get('/api/meta',headers=headers).json()['admin_field_trial']
    assert meta['authorized'] is True and meta['crops']==[]
    assert meta['leaf_declaration_allowed'] is False
    record=upload(client,headers)
    assert confirmation(client,headers,record,leaf_confirmed=True).status_code==422
    assert calls==[]


def test_low_confidence_real_registry_shape_is_per_image_reference(admin_trial,monkeypatch):
    from types import SimpleNamespace
    from app.models import ModelRegistry
    app,client,headers,settings,recognition,calls=admin_trial
    registry=ModelRegistry(settings,app.state.registry.knowledge)
    candidates=[{'id':'cucumber_anthracnose','name':'synthetic A','score':.45},
                {'id':'cucumber_downy_mildew','name':'synthetic B','score':.35},
                {'id':'cucumber_gummy_stem_blight','name':'synthetic C','score':.20}]
    metadata={'labels':[c['id'] for c in candidates], 'threshold':.7,'margin':.12,
              'version':'synthetic-expert','development_ready':False,'validated':False}
    read=SimpleNamespace(identity=('synthetic',))
    registry._metadata=lambda *a,**k:(metadata,read)
    registry.cache['cucumber']=(read.identity,SimpleNamespace(predict=lambda _:candidates))
    app.state.registry.predict=registry.predict
    record=upload(client,headers)
    response=confirmation(client,headers,record,leaf_confirmed=True)
    assert response.status_code==200,response.text
    value=response.json()
    prediction=value['versions'][-1]
    assert prediction['status']=='uncertain'
    assert prediction['rejection_reason']=='low_confidence'
    assert prediction['reference_only'] is True and prediction['disease_id'] is None
    assert prediction['candidates']==candidates and prediction['expert_called'] is True
    assert prediction['experimental'] is True and prediction['field_verified'] is False
    with app.state.field_trial.connection() as db:
        import json
        saved=json.loads(db.execute('SELECT payload FROM trial_predictions WHERE request_id=?',
                                   (prediction['request_id'],)).fetchone()[0])
    assert saved['reference_only'] is True and saved['rejection_reason']=='low_confidence'


def retention_rows(app):
    with app.state.field_trial.connection() as db:
        return [dict(r) for r in db.execute('SELECT * FROM trial_retention_journal')]


def test_inference_failure_keeps_original_in_managed_quarantine(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    existing=upload(client,headers)
    raw_before={p:p.read_bytes() for p in (settings.runtime/'originals').rglob('*.bin')}
    def fail(_):raise RuntimeError('synthetic inference failure')
    app.state.crop_recognizer.predict=fail
    with pytest.raises(RuntimeError):upload(client,headers)
    rows=retention_rows(app)
    assert sorted(r['state'] for r in rows)==['linked','quarantined']
    assert all(p.read_bytes()==content for p,content in raw_before.items())
    for r in rows:
        assert (settings.runtime/r['relative_path']).is_file()
    assert app.state.store.get('u_dev-admin',existing['id']) is not None


@pytest.mark.parametrize('after_commit',[False,True])
def test_case_commit_failure_never_deletes_original_or_lies_about_commit(admin_trial,after_commit):
    app,client,headers,settings,recognition,calls=admin_trial
    normal=app.state.store.save
    def fail(owner,case):
        if after_commit:normal(owner,case)
        raise RuntimeError('synthetic storage failure')
    app.state.store.save=fail
    result=client.post('/api/cases',headers=headers,files={'file':photo()},data={'retention_consent':CONSENT_VERSION})
    assert result.status_code==503
    assert result.json()['detail']['case_persisted'] is after_commit
    rows=retention_rows(app)
    assert len(rows)==1
    assert rows[0]['state']==('linked' if after_commit else 'quarantined')
    assert (settings.runtime/rows[0]['relative_path']).read_bytes()==photo()[1]


def test_restart_recovers_interrupted_retention_without_promoting_labels(admin_trial):
    app,client,headers,settings,recognition,calls=admin_trial
    policy=app.state.field_trial
    policy.retain_original('u_dev-admin','a'*32,'b'*32,photo()[1])
    assert retention_rows(app)[0]['state']=='indexed'
    restarted=create_app(settings)
    row=retention_rows(restarted)[0]
    assert row['state']=='quarantined' and row['error']=='case_not_committed'
    assert (settings.runtime/row['relative_path']).read_bytes()==photo()[1]
