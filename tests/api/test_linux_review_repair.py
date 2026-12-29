"""Deterministic review-blocker negatives, independent of real model inference."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
from threading import Event,RLock
from types import SimpleNamespace
import uuid

import pytest
from app import linux_verified_generation as linux
from app.admin_field_trial import admin_trial_active

WATCH=linux.LinuxSourceWatch
ROOT=Path(os.environ.get('AGRIVISION_TEST_BASE',Path(__file__).resolve().parents[2]))
spec=importlib.util.spec_from_file_location('_review_fixture',ROOT/'tests/api/test_linux_controlled_http.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
system=old.system


@pytest.fixture
def admin_hash():
    from app.auth import hash_admin_password
    return hash_admin_password('test-account')


class ObservedLock:
    def __init__(self):self.lock=RLock();self.attempts=0;self.second_attempt=Event();self.second_acquired=Event()
    def __enter__(self):
        self.attempts+=1;second=self.attempts==2
        if second:self.second_attempt.set()
        self.lock.acquire()
        if second:self.second_acquired.set()
    def __exit__(self,*_):self.lock.release()


def test_consumed_event_cannot_be_missed_by_concurrent_commit_check(monkeypatch):
    consumed=Event();release=Event();committed=Event();read_count=[]
    def read(*_):
        read_count.append(1)
        if len(read_count)==1:
            consumed.set();assert release.wait(3);return b'mutation event'
        raise BlockingIOError()
    monkeypatch.setattr(linux,'os',SimpleNamespace(read=read,close=lambda _:None))
    watch=object.__new__(WATCH);watch.fd=909090;watch.invalid=False;watch.lock=ObservedLock()
    def commit_check():watch.check();committed.set()
    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(watch.check)
        assert consumed.wait(2)
        second=pool.submit(commit_check)
        try:
            assert watch.lock.second_attempt.wait(2)
            assert not watch.lock.second_acquired.is_set()
        finally:release.set()
        with pytest.raises(RuntimeError,match='mutation'):first.result(2)
        with pytest.raises(RuntimeError,match='proof'):second.result(2)
    assert not committed.is_set() and len(read_count)==1 and watch.invalid


def test_close_cannot_race_with_destructive_event_read(monkeypatch):
    consumed=Event();release=Event();closed=[]
    def read(*_):consumed.set();assert release.wait(3);return b'mutation event'
    monkeypatch.setattr(linux,'os',SimpleNamespace(read=read,close=closed.append))
    watch=object.__new__(WATCH);watch.fd=909091;watch.invalid=False;watch.lock=ObservedLock()
    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(watch.check);assert consumed.wait(2)
        second=pool.submit(watch.close)
        try:
            assert watch.lock.second_attempt.wait(2)
            assert not watch.lock.second_acquired.is_set() and not closed
        finally:release.set()
        with pytest.raises(RuntimeError):first.result(2)
        second.result(2)
    assert watch.fd is None and watch.invalid and closed==[909091]
    with pytest.raises(RuntimeError):watch.check()


def test_anonymous_meta_never_enters_administrator_model_scope(system,monkeypatch):
    s=system;seen=[];native=s.generation.components[0].status
    def status():seen.append(admin_trial_active(s.settings));return native()
    monkeypatch.setattr(s.generation.components[0],'status',status)
    headers=dict(s.client.headers);s.client.headers.pop('Authorization')
    try:
        response=s.client.get('/api/meta');assert response.status_code==200
        assert seen==[False]
        assert response.json()['admin_field_trial']['authorized'] is False
        assert response.json()['admin_field_trial']['leaf_declaration_allowed'] is False
        assert not any(m.get('validation_scope')=='authenticated-admin-field-trial' for m in response.json()['models'])
    finally:s.client.headers.update(headers)
    assert s.client.get('/api/meta').status_code==200 and seen[-1] is True


def fail_source():raise RuntimeError('synthetic source mutation')


def feedback(s,record):
    route=f"/api/cases/{record['id']}/images/{record['images'][0]['id']}/feedback"
    payload={'submission_id':uuid.uuid4().hex,'expected_request_id':record['versions'][-1]['request_id'],
        'expected_revision':0,'retain_consent':True,'crop':'cucumber','diagnosis':'uncertain','note':'synthetic'}
    return route,payload


def test_invalid_source_closes_meta_but_preserves_health_records_feedback_logout(system,monkeypatch):
    s=system;record=old.upload(s);route,payload=feedback(s,record)
    monkeypatch.setattr(s.generation.watch,'check',fail_source)
    meta=s.client.get('/api/meta')
    assert meta.status_code==200
    assert not meta.json()['crop_recognition']['ready']
    assert all(not model['ready'] for model in meta.json()['models'])
    assert meta.json()['admin_field_trial']['crops']==[]
    assert s.runtime.manager.active is None and s.runtime.blocked
    assert s.client.get('/api/health').status_code==200
    assert s.client.get('/api/cases/'+record['id']).status_code==200
    assert s.client.get(route).status_code==200
    saved=s.client.post(route,json=payload)
    assert saved.status_code==200 and saved.json()['revision']==1
    assert s.client.get(route).json()['feedback']['revision']==1
    assert old.durable(s,record)['versions']==record['versions']
    assert s.client.post('/api/auth/logout').status_code==204
    assert s.client.get('/api/cases').status_code==401
    # Authentication remains available after a model failure.
    assert s.client.post('/api/auth/login',json={'username':'admin','password':'test-account'}).status_code==200


def test_model_failure_during_feedback_does_not_misreport_committed_write(system,monkeypatch):
    s=system;record=old.upload(s);route,payload=feedback(s,record)
    original=s.app.state.field_trial.save_feedback
    def save(*args,**kwargs):
        result=original(*args,**kwargs)
        monkeypatch.setattr(s.generation.watch,'check',fail_source)
        return result
    monkeypatch.setattr(s.app.state.field_trial,'save_feedback',save)
    response=s.client.post(route,json=payload)
    assert response.status_code==200 and response.json()['revision']==1
    assert s.client.get(route).json()['feedback']['revision']==1
    assert s.client.post('/api/auth/logout').status_code==204


def test_metadata_exit_failure_sanitizes_readiness_without_retrying_handler(system,monkeypatch):
    s=system;native=s.generation.components[1].status;calls=[]
    def status():
        result=native();calls.append(1)
        monkeypatch.setattr(s.generation.watch,'check',fail_source)
        return result
    monkeypatch.setattr(s.generation.components[1],'status',status)
    response=s.client.get('/api/meta')
    assert response.status_code==200 and len(calls)==1
    assert not response.json()['crop_recognition']['ready']
    assert all(not model['ready'] for model in response.json()['models'])
    assert s.runtime.blocked and s.runtime.manager.active is None
    assert s.client.get('/api/health').status_code==200
