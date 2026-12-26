from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib.util
import json
import socket
from threading import Event,Thread
import time

import httpx
import pytest
import uvicorn

from conftest import ROOT
from app import application
from app.auth import hash_admin_password
from app.config import Settings
from app.verified_http import VerifiedHTTPRuntime
from app.request_transaction import StagedDatabase
from ml.agrivision_ml import inference

spec=importlib.util.spec_from_file_location('original_trial_test_helpers',ROOT/'tests/api/test_owner_local_trial.py')
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)


def pins(root):
    return {path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob('*') if path.is_file()}


def revision(settings,offset,legacy=False):
    for bundle_id in ('crop-identification','maize'):
        path,_=fixtures.bundle(settings,bundle_id)
        if not offset and not legacy:continue
        source=json.loads((path/'source-metadata.json').read_text())
        metadata=json.loads((path/'metadata.json').read_text())
        source['temperature']=1.+offset;metadata['temperature']=1.+offset
        if legacy and bundle_id!='crop-identification':
            source.pop('task',None);metadata.pop('task',None)
        source_spec=fixtures.save(path/'source-metadata.json',source)
        report=json.loads((path/'owner-trial-report.json').read_text())
        report['source_metadata']=source_spec;report['runtime_sha256']=fixtures.trial.runtime_sha256(metadata)
        report_spec=fixtures.save(path/'owner-trial-report.json',report)
        review=json.loads((path/'owner-trial-approval.json').read_text())
        binding=review['identity']['trial_bindings'][bundle_id]
        binding.update(report_sha256=report_spec['sha256'],runtime_sha256=report['runtime_sha256'])
        review_spec=fixtures.save(path/'owner-trial-approval.json',review)
        metadata['owner_local_trial']['report']=report_spec;metadata['owner_local_trial']['review']=review_spec
        fixtures.save(path/'metadata.json',metadata)


@contextmanager
def running(settings,monkeypatch,*,trusted=True,workers=1):
    calls=fixtures.fake_predictor(monkeypatch)
    app=application.create_app(settings)
    runtime=VerifiedHTTPRuntime(app,settings,trusted_control=trusted,worker_count=workers)
    generation=None
    if runtime.enabled:
        generation=runtime.build(settings.models,pins(settings.models));runtime.publish(generation)
    listener=socket.socket();listener.bind(('127.0.0.1',0));port=listener.getsockname()[1];listener.listen(128)
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,access_log=False,log_level='error',loop='asyncio'))
    thread=Thread(target=server.run,kwargs={'sockets':[listener]},daemon=True);thread.start()
    deadline=time.monotonic()+10
    while not server.started and thread.is_alive() and time.monotonic()<deadline:time.sleep(.01)
    assert server.started
    client=httpx.Client(base_url=f'http://127.0.0.1:{port}',trust_env=False,timeout=15)
    try:
        assert client.post('/api/cases').status_code==401
        login=client.post('/api/auth/login',json={'username':'admin','password':'test-account'})
        login.raise_for_status();client.headers['Authorization']='Bearer '+login.json()['access_token']
        yield app,runtime,generation,client,calls
    finally:
        client.close();server.should_exit=True;thread.join(10);runtime.close()


@pytest.fixture
def settings(tmp_path):
    (tmp_path/'knowledge').mkdir()
    (tmp_path/'knowledge/cards.json').write_bytes((ROOT/'knowledge/cards.json').read_bytes())
    value=Settings(root=tmp_path,runtime=tmp_path/'docs/local/runtime',models=tmp_path/'docs/local/models',
        device='cpu',allow_owner_local_trial=True,allow_experimental_models=True,serve_web=False,
        secret_file=None,admin_password_hash=hash_admin_password('test-account'),recognition_per_minute=10000)
    revision(value,0)
    return value


def upload(client):
    response=client.post('/api/cases',files=fixtures.image())
    assert response.status_code==201,response.text
    return response.json()


def confirm(client,record):
    return client.post('/api/cases/'+record['id']+'/images/'+record['images'][0]['id']+'/crop',
        json={'crop':'maize','leaf_confirmed':True,'expected_request_id':record['versions'][-1]['request_id']})


def persisted(app,record):
    with app.state.store.persistent.connection() as db:
        return db.execute('SELECT payload FROM cases WHERE id=?',(record['id'],)).fetchone()['payload']


def test_real_http_normal_commit_and_other_case_isolation(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,_generation,client,calls):
        first=upload(client);second=upload(client);unchanged=persisted(app,second)
        result=confirm(client,first)
        assert result.status_code==200,result.text
        assert result.json()['status']=='identified' and 'expert' in calls
        assert json.loads(persisted(app,first))['disease_id']=='maize_common_rust'
        assert persisted(app,second)==unchanged
        assert all((settings.runtime/'images'/first['id']/(image['id']+'.jpg')).exists() for image in first['images'])
        assert runtime.manager.active is not None


def test_revoke_during_native_expert_never_writes_or_returns_prediction(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,generation,client,_calls):
        record=upload(client);before=persisted(app,record)
        feedback_before=app.state.crop_feedback.pending()
        entered,finish=Event(),Event()
        original=inference.Predictor.predict_with_ood
        def held(self,image):
            entered.set();assert finish.wait(8);return original(self,image)
        monkeypatch.setattr(inference.Predictor,'predict_with_ood',held)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(confirm,client,record)
            assert entered.wait(8)
            runtime.stop('maize');finish.set()
            response=future.result(timeout=10)
        assert response.status_code==409,response.text
        assert 'candidates' not in response.json() and 'disease_id' not in response.json()
        assert persisted(app,record)==before
        assert app.state.crop_feedback.pending()==feedback_before
        assert generation.revoked.is_set()
        with pytest.raises(ValueError):runtime.rollback(generation)


def test_commit_first_is_atomic_with_later_stop(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,_generation,client,_calls):
        record=upload(client)
        entered,finish,stopped=Event(),Event(),Event()
        original=StagedDatabase.publish
        def held(self):entered.set();assert finish.wait(8);return original(self)
        monkeypatch.setattr(StagedDatabase,'publish',held)
        with ThreadPoolExecutor(max_workers=2) as pool:
            commit=pool.submit(confirm,client,record)
            assert entered.wait(8)
            def stop():runtime.stop('maize');stopped.set()
            revoke=pool.submit(stop)
            assert not stopped.wait(.05)
            finish.set();response=commit.result(timeout=10);revoke.result(timeout=10)
        assert response.status_code==200,response.text
        assert json.loads(persisted(app,record))['disease_id']=='maize_common_rust'
        assert stopped.is_set()


def test_optional_offline_construction_failure_keeps_only_valid_current(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,generation,client,_calls):
        def broken():raise ValueError('New independent package is corrupt')
        with pytest.raises(ValueError):runtime.prepare_and_publish(broken)
        assert runtime.manager.active is generation and not runtime.blocked
        assert confirm(client,upload(client)).status_code==200


def test_required_construction_failure_blocks_old_and_uncommitted_work(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,generation,client,_calls):
        record=upload(client);before=persisted(app,record)
        entered,finish=Event(),Event()
        original=inference.Predictor.predict_with_ood
        def held(self,image):entered.set();assert finish.wait(8);return original(self,image)
        monkeypatch.setattr(inference.Predictor,'predict_with_ood',held)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(confirm,client,record);assert entered.wait(8)
            def broken():raise ValueError('Required configuration cannot construct')
            with pytest.raises(ValueError):runtime.prepare_and_publish(broken,required=True,expected_identity='0'*64)
            finish.set();response=future.result(timeout=10)
        assert response.status_code==409
        assert persisted(app,record)==before and generation.revoked.is_set()
        assert confirm(client,record).status_code==503


def test_package_change_uses_new_complete_generation_and_revoked_identity_cannot_return(settings,monkeypatch):
    alternate=replace(settings,models=settings.root/'docs/local/new-models')
    revision(alternate,.1)
    with running(settings,monkeypatch) as (_app,runtime,old,client,_calls):
        runtime.prepare_and_publish(lambda:runtime.build(alternate.models,pins(alternate.models)))
        assert runtime.manager.active.root==alternate.models
        assert confirm(client,upload(client)).status_code==200
        runtime.rollback(old)
        assert runtime.manager.active is old
        runtime.stop('maize')
        with pytest.raises(ValueError):runtime.rollback(old)


@pytest.mark.parametrize('trusted,workers',[(False,1),(True,2)])
def test_no_trusted_source_or_multiple_workers_disables_reuse(settings,monkeypatch,trusted,workers):
    with running(settings,monkeypatch,trusted=trusted,workers=workers) as (_app,runtime,generation,client,_calls):
        assert not runtime.enabled and generation is None
        assert confirm(client,upload(client)).status_code==200


def test_authorization_change_during_optional_preparation_invalidates_old(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,generation,client,_calls):
        def broken():
            monkeypatch.setenv('AGRIVISION_REVIEWER_IDS','another-independent-reviewer')
            raise ValueError('Prepared package failed after policy changed')
        with pytest.raises(ValueError):runtime.prepare_and_publish(broken)
        assert runtime.blocked and generation.revoked.is_set()
        assert client.post('/api/cases',files=fixtures.image()).status_code==503


def test_durable_revocation_blocks_full_verification_fallback_after_restart(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,_generation,_client,_calls):
        runtime.stop('maize')
    with running(settings,monkeypatch,trusted=False) as (_app,runtime,_generation,client,calls):
        assert not runtime.enabled
        record=upload(client);response=confirm(client,record)
        assert response.status_code==422,response.text
        assert 'expert' not in calls


def test_fallback_rehashes_same_size_restored_mtime_corruption(settings,monkeypatch):
    import os
    with running(settings,monkeypatch,trusted=False) as (_app,_runtime,_generation,client,calls):
        assert confirm(client,upload(client)).status_code==200
        before=calls.count('expert')
        path=settings.models/'maize/weights.pt';original=path.stat();content=path.read_bytes()
        path.write_bytes(b'X'*len(content))
        os.utime(path,ns=(original.st_atime_ns,original.st_mtime_ns))
        assert confirm(client,upload(client)).status_code==422
        assert calls.count('expert')==before


def test_binding_cannot_cross_another_runtime(settings):
    from app.owner_trial import owner_trial_binding,owner_trial_context
    other=replace(settings,runtime=settings.root/'docs/local/another-runtime')
    with owner_trial_context(settings):
        with pytest.raises(ValueError):
            with owner_trial_binding(other):pass


def test_uncontrolled_format_change_before_commit_fails_without_publishing(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,_calls):
        record=upload(client);before=persisted(app,record)
        original=inference.Predictor.predict_with_ood
        def changed(self,image):
            result=original(self,image)
            (settings.models/'maize/bundle.json').write_text('{}')
            return result
        monkeypatch.setattr(inference.Predictor,'predict_with_ood',changed)
        response=confirm(client,record)
        assert response.status_code==409,response.text
        assert persisted(app,record)==before


def test_clear_observation_makes_the_next_new_photo_cold_without_reloading_package(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,generation,client,calls):
        upload(client);upload(client)
        assert calls.count('crop')==1
        crop=generation.components[1];predictor=crop._cache[1]
        app.state.crop_recognizer.clear_observations()
        upload(client)
        assert calls.count('crop')==2 and crop._cache[1] is predictor
        with runtime.evaluation_scope():
            assert runtime._selected()[1] is crop


def test_corrupt_revocation_source_fails_closed_without_cached_or_old_result(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,_generation,client,_calls):
        runtime.ledger.write_text('[]')
        response=client.post('/api/cases',files=fixtures.image())
        assert response.status_code==503 and runtime.blocked


def test_required_unknown_target_never_defaults_to_the_old_generation(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,generation,client,_calls):
        with pytest.raises(ValueError):runtime.prepare_and_publish(lambda:generation,required=True)
        assert generation.revoked.is_set() and runtime.blocked
        assert client.post('/api/cases',files=fixtures.image()).status_code==503


def test_a_repeated_confirmation_cannot_return_disabled_stored_prediction(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,runtime,_generation,client,calls):
        result=confirm(client,upload(client));result.raise_for_status();record=result.json()
        expert_calls=calls.count('expert')
        runtime.stop('maize')
        response=client.post('/api/cases/'+record['id']+'/images/'+record['images'][0]['id']+'/crop',
            json={'crop':'maize','expected_request_id':record['versions'][-1]['request_id']})
        assert response.status_code==200,response.text
        assert response.json()['status']=='unsupported_crop_disease' and response.json()['disease_id'] is None
        assert json.loads(persisted(app,record))['disease_id'] is None
        assert calls.count('expert')==expert_calls


def test_offline_failure_after_current_namespace_changed_invalidates_old(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,generation,client,_calls):
        def broken():
            (settings.models/'maize/bundle.json').write_text('{}')
            raise ValueError('Changed active format before construction failed')
        with pytest.raises(ValueError):runtime.prepare_and_publish(broken)
        assert runtime.blocked and generation.revoked.is_set()
        assert client.post('/api/cases',files=fixtures.image()).status_code==503


def test_stop_during_offline_preparation_cannot_auto_enable_a_new_package(settings,monkeypatch):
    alternate=replace(settings,models=settings.root/'docs/local/new-models')
    revision(alternate,.1)
    with running(settings,monkeypatch) as (_app,runtime,_generation,_client,_calls):
        entered,finish=Event(),Event()
        def builder():
            entered.set();assert finish.wait(8)
            return runtime.build(alternate.models,pins(alternate.models))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(runtime.prepare_and_publish,builder)
            assert entered.wait(8);runtime.stop('maize');finish.set()
            with pytest.raises((RuntimeError,ValueError)):future.result(timeout=10)
        assert runtime.blocked and runtime.manager.active is None


def test_existing_legacy_classification_without_task_keeps_native_load_semantics(settings,monkeypatch):
    legacy_settings=replace(settings,models=settings.root/'docs/local/legacy-models')
    revision(legacy_settings,0,legacy=True)
    with running(legacy_settings,monkeypatch) as (_app,_runtime,_generation,client,calls):
        response=confirm(client,upload(client))
        assert response.status_code==200,response.text
        assert response.json()['status']=='identified' and calls.count('expert')==1
