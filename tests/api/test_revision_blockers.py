"""Disposable synthetic input and real isolated loopback failure-path proofs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from threading import Event

import pytest

from test_verified_http import settings as settings, running, revision, pins, upload, confirm, persisted, fixtures
from app.request_transaction import StagedDatabase
from app.store import Store
from app import application
from app.crop_feedback import CropFeedback
from app.verified_http import VerifiedHTTPRuntime
from ml.agrivision_ml import inference


def fail_effect():
    raise OSError('synthetic postcommit feedback fault')


def test_committed_effect_failure_retains_database_photo_and_success(tmp_path):
    store=Store(tmp_path/'cases.sqlite3');transaction=StagedDatabase(store)
    path=tmp_path/'images/photo.jpg'
    try:
        with transaction.context():
            transaction.stage_image(path,b'synthetic')
            store.save('owner',{'id':'one','created_at':'now','updated_at':'now','status':'identified'})
            transaction.effects.append(fail_effect)
        try:transaction.publish()
        except OSError:pass
        assert store.get('owner','one') is not None
        assert path.read_bytes()==b'synthetic'
        assert transaction.committed and transaction.finalization_errors
    finally:transaction.close()


def test_http_postcommit_effect_failure_returns_original_success(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,_calls):
        original=StagedDatabase.publish
        def effects_fail(self):
            self.effects.append(fail_effect)
            return original(self)
        monkeypatch.setattr(StagedDatabase,'publish',effects_fail)
        response=client.post('/api/cases',files=fixtures.image())
        assert response.status_code==201,response.text
        record=response.json()
        assert persisted(app,record)
        assert (settings.runtime/'images'/record['id']/(record['images'][0]['id']+'.jpg')).exists()


def test_required_v2_then_v3_and_authorized_v2_rollback(settings,monkeypatch):
    v2=replace(settings,models=settings.root/'docs/local/v2');revision(v2,.1)
    v3=replace(settings,models=settings.root/'docs/local/v3');revision(v3,.2)
    with running(settings,monkeypatch) as (_app,runtime,_v1,client,_calls):
        second=runtime.build(v2.models,pins(v2.models))
        runtime.prepare_and_publish(lambda:second,required=True,expected_identity=second.identity)
        third=runtime.prepare_and_publish(lambda:runtime.build(v3.models,pins(v3.models)))
        assert runtime.manager.active is third
        runtime.rollback(second)
        assert runtime.manager.active is second and not runtime.blocked
        assert confirm(client,upload(client)).status_code==200


def test_bad_optional_candidate_does_not_revoke_valid_current(settings,monkeypatch):
    v2=replace(settings,models=settings.root/'docs/local/bad-policy');revision(v2,.1)
    with running(settings,monkeypatch) as (_app,runtime,old,client,_calls):
        candidate=runtime.build(v2.models,pins(v2.models));candidate.policy=('wrong',)
        with pytest.raises(ValueError):runtime.prepare_and_publish(lambda:candidate)
        assert runtime.manager.active is old and not old.revoked.is_set() and not runtime.blocked
        assert candidate.closed
        assert confirm(client,upload(client)).status_code==200


def test_epoch_check_publish_gap_and_stop_are_atomically_ordered(settings,monkeypatch):
    v2=replace(settings,models=settings.root/'docs/local/newer');revision(v2,.1)
    with running(settings,monkeypatch) as (_app,runtime,_old,_client,_calls):
        entered,release,attempted,stopped=Event(),Event(),Event(),Event()
        original=runtime.publish
        def held(candidate,*args,**kwargs):
            entered.set();assert release.wait(8)
            return original(candidate,*args,**kwargs)
        monkeypatch.setattr(runtime,'publish',held)
        with ThreadPoolExecutor(max_workers=2) as pool:
            publish=pool.submit(runtime.prepare_and_publish,lambda:runtime.build(v2.models,pins(v2.models)))
            assert entered.wait(8)
            def stop():
                attempted.set();runtime.stop('maize');stopped.set()
            revoke=pool.submit(stop);assert attempted.wait(8)
            # Old tree lets stop finish at precisely this publication gap.
            stopped.wait(.1);release.set()
            try:publish.result(timeout=10)
            except RuntimeError:pass
            revoke.result(timeout=10)
        assert 'maize' in runtime.disabled
        assert runtime.manager.active is None
        assert json.loads(runtime.ledger.read_text()).get('disabled_packages')==['maize']


@pytest.mark.parametrize('gate,experimental',[(False,False),(False,True),(True,True),(True,False)])
def test_native_leaf_flag_combination_is_preserved(settings,monkeypatch,gate,experimental):
    value=replace(settings,allow_experimental_leaf_gate=gate,allow_experimental_models=experimental)
    fixtures.fake_predictor(monkeypatch)
    parent=inference.Predictor;options=[]
    class Observed(parent):
        def __init__(self,path,device,**kwargs):
            options.append((path.name,kwargs.get('allow_experimental_leaf_gate',False)))
            super().__init__(path,device,**kwargs)
    monkeypatch.setattr(inference,'Predictor',Observed)
    if gate and not experimental:
        with pytest.raises(ValueError,match='experimental-model opt-in'):application.create_app(value)
        return
    app=application.create_app(value)
    runtime=VerifiedHTTPRuntime(app,value,trusted_control=True,worker_count=1)
    try:
        candidate=runtime.build(value.models,pins(value.models))
        try:assert ('crop-identification',gate) in options
        finally:candidate.revoke()
    finally:runtime.close()


@pytest.mark.parametrize('after_commit',[False,True])
def test_http_commit_fault_before_and_after_has_accurate_sql_file_semantics(settings,monkeypatch,after_commit):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,_calls):
        original=StagedDatabase._commit
        def fault(self,db):
            if after_commit:original(self,db)
            raise OSError('synthetic commit acknowledgement' if after_commit else 'synthetic precommit failure')
        monkeypatch.setattr(StagedDatabase,'_commit',fault)
        response=client.post('/api/cases',files=fixtures.image())
        with app.state.store.persistent.connection() as db:
            count=db.execute('SELECT COUNT(*) FROM cases').fetchone()[0]
        images=list((settings.runtime/'images').rglob('*.jpg'))
        assert response.status_code==(201 if after_commit else 409),response.text
        assert count==len(images)==int(after_commit)
        assert app.state.crop_feedback.pending()==[]


@pytest.mark.parametrize('after_append',[False,True])
def test_nontransactional_feedback_fault_and_http_retry_do_not_duplicate_committed_case(settings,monkeypatch,after_append):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,_calls):
        record=upload(client)
        original=CropFeedback._append
        def fault(self,event):
            if after_append:original(self,event)
            raise OSError('synthetic feedback failure')
        monkeypatch.setattr(CropFeedback,'_append',fault)
        response=confirm(client,record)
        assert response.status_code==200,response.text
        saved=persisted(app,record)
        assert json.loads(saved)['disease_id']=='maize_common_rust'
        assert len(app.state.crop_feedback.pending())==int(after_append)
        # An old optimistic token is not silently replayed after a committed response.
        retry=confirm(client,record)
        assert retry.status_code==409,retry.text
        assert persisted(app,record)==saved
        assert len(app.state.crop_feedback.pending())==int(after_append)


def test_postcommit_cleanup_failure_never_changes_success_to_a_false_conflict(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,_calls):
        original=StagedDatabase.close
        def close(self):
            original(self)
            raise OSError('synthetic cleanup failure after closing')
        monkeypatch.setattr(StagedDatabase,'close',close)
        record=upload(client)
        assert json.loads(persisted(app,record))['id']==record['id']


def test_bounded_snapshot_refuses_before_inference_or_writing(settings,monkeypatch):
    with running(settings,monkeypatch) as (app,_runtime,_generation,client,calls):
        monkeypatch.setattr(StagedDatabase,'MAX_SNAPSHOT_BYTES',1)
        response=client.post('/api/cases',files=fixtures.image())
        assert response.status_code==503,response.text
        assert calls==[]
        with app.state.store.persistent.connection() as db:
            assert db.execute('SELECT COUNT(*) FROM cases').fetchone()[0]==0


def test_optional_builder_returning_current_does_not_destroy_current(settings,monkeypatch):
    with running(settings,monkeypatch) as (_app,runtime,current,client,_calls):
        with pytest.raises(ValueError):runtime.prepare_and_publish(lambda:current)
        assert runtime.manager.active is current and not current.revoked.is_set()
        assert confirm(client,upload(client)).status_code==200


def test_stop_first_discards_prepared_resources_and_remains_disabled_after_restart(settings,monkeypatch):
    v2=replace(settings,models=settings.root/'docs/local/after-stop');revision(v2,.1)
    with running(settings,monkeypatch) as (_app,runtime,_old,_client,_calls):
        ready,release=Event(),Event();prepared=[]
        def builder():
            candidate=runtime.build(v2.models,pins(v2.models));prepared.append(candidate)
            ready.set();assert release.wait(8)
            return candidate
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(runtime.prepare_and_publish,builder)
            assert ready.wait(8)
            runtime.stop('maize');release.set()
            with pytest.raises(RuntimeError):future.result(timeout=10)
        assert runtime.manager.active is None and 'maize' in runtime.disabled
        assert prepared[0].closed and prepared[0] not in runtime.prepared
        assert v2.models not in runtime.root_guards
    app=application.create_app(settings)
    restarted=VerifiedHTTPRuntime(app,settings,trusted_control=True,worker_count=1)
    try:
        assert 'maize' in restarted.disabled
        with pytest.raises(ValueError,match='disabled'):restarted.build(v2.models,pins(v2.models))
        assert restarted.manager.active is None
    finally:restarted.close()


def test_rollback_rechecks_current_authorization_without_reviving_revoked_versions(settings,monkeypatch):
    v2=replace(settings,models=settings.root/'docs/local/v2-auth');revision(v2,.1)
    with running(settings,monkeypatch) as (_app,runtime,old,_client,_calls):
        runtime.prepare_and_publish(lambda:runtime.build(v2.models,pins(v2.models)))
        monkeypatch.setenv('AGRIVISION_REVIEWER_IDS','another-independent-reviewer')
        with pytest.raises(ValueError):runtime.rollback(old)
        assert runtime.manager.active is None and runtime.blocked
        assert old.closed
