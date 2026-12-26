"""Default-off single-process local runtime with transactional model publication.

No HTTP management routes. The trusted in-process control methods are the ONLY
write/revoke path while immutable generations hold package handles. If that
contract or the single-process Windows guard is absent, use complete per-request
verification and no cross-request observation/proof reuse.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import ctypes
from ctypes import wintypes
from dataclasses import replace
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from threading import RLock
import time

from starlette.responses import JSONResponse, Response

from ml.agrivision_ml import model_bundle
from ml.agrivision_ml.review import accepted_reviewer_ids
from . import crop_recognition, models, owner_trial
from .crop_recognition_cache import CropRecognizer as CachedCropRecognizer
from .owner_trial_integrity_lease import IntegrityLease
from .request_transaction import StagedDatabase, StaleTransaction, SnapshotLimitError, CommitOutcomeUnknown
from .verified_generation import CURRENT, Generation, GenerationManager

ACTIVE=ContextVar('verified_http_runtime',default=None)
REQUEST=ContextVar('verified_http_request',default=None)
LOADING=ContextVar('verified_http_loading',default=False)
_INSTALLED=False
LOGGER=logging.getLogger(__name__)


def _package_id(pins, prefix):
    kind='legacy' if prefix+'/metadata.json' in pins else 'v2'
    metadata=pins[prefix+('/metadata.json' if kind=='legacy' else '/bundle.json')]
    return _identity_id(prefix,kind,metadata,pins[prefix+'/weights.pt'])


def _identity_id(package,kind,metadata,weights):
    return hashlib.sha256(json.dumps([package,kind,metadata,weights]).encode()).hexdigest()


class ProcessGuard:
    def __init__(self,root):
        self.handle=None;self.pid=os.getpid();self.kernel=None
        if os.name!='nt':return
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateMutexW.argtypes=[ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype=wintypes.HANDLE
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        name='Local\\AgriVisionVerified-'+hashlib.sha256(str(Path(root).resolve()).casefold().encode()).hexdigest()
        handle=self.kernel.CreateMutexW(None,False,name)
        if not handle:raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error()==183:
            self.kernel.CloseHandle(handle)
        else:self.handle=handle
    @property
    def valid(self):return bool(self.handle) and os.getpid()==self.pid
    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None


def install_hooks():
    global _INSTALLED
    if _INSTALLED:return
    _INSTALLED=True
    original_read=model_bundle.read_bundle
    original_sha=owner_trial._file_sha
    original_artifact=model_bundle.artifact_sha256
    def read(directory,**kwargs):
        runtime=ACTIVE.get()
        return original_read(directory,**kwargs) if runtime is None else runtime.read(directory,original_read,kwargs)
    def digest(path,original):
        runtime=ACTIVE.get();request=REQUEST.get();generation=CURRENT.get()
        if runtime is not None and generation is not None:return generation.digest(path)
        return request['lease'].digest(path,original) if request is not None else original(path)
    model_bundle.read_bundle=read
    models.read_bundle=read;crop_recognition.read_bundle=read
    owner_trial._file_sha=lambda path:digest(path,original_sha)
    model_bundle.artifact_sha256=lambda path:digest(path,original_artifact)


class VerifiedHTTPRuntime:
    def __init__(self,app,settings,*,trusted_control=False,worker_count=None,ledger=None,on_timing=None):
        install_hooks()
        self.app,self.settings=app,settings
        self.lock=RLock();self.epoch=0;self.blocked=False;self.disabled=set();self.closed=False
        self.configuration_lock=RLock()
        self.required_identity=None
        self.guard=ProcessGuard(settings.models)
        self.root_guards={Path(settings.models).resolve():self.guard}
        self.trusted=trusted_control is True
        self.enabled=bool(self.trusted and worker_count==1 and os.environ.get('WEB_CONCURRENCY','1')=='1'
                          and self.guard.valid and settings.allow_owner_local_trial is True)
        self.fallback_reason=None if self.enabled else 'No trusted single-process immutable control contract'
        if not self.enabled:self.guard.close()
        self.manager=GenerationManager('loopback-admin-http')
        self.ledger=Path(ledger or settings.runtime/'revoked-packages.json')
        self.revoked=set()
        try:self._refresh_ledger()
        except (ValueError,OSError):
            self.enabled=False;self.blocked=True;self.guard.close()
            self.fallback_reason='Revocation source unreadable; explicit repair required'
        self.on_timing=on_timing;self.generations=[];self.prepared=set()
        self._registry_class=type(app.state.registry)
        self._crop_class=crop_recognition.CropRecognizer
        self._knowledge=app.state.chat.knowledge
        self.fallback=self._components(settings,False)
        self._wire_components(app.state.registry,app.state.crop_recognizer)
        app.state.verified_runtime=self

    def _components(self,settings,cached):
        registry=self._registry_class(settings,self._knowledge)
        crop=(CachedCropRecognizer(settings,identity_provider=lambda:CURRENT.get().identity if CURRENT.get() else None)
              if cached else self._crop_class(settings))
        return registry,crop

    def _selected(self):
        generation=CURRENT.get()
        return generation.components if generation is not None else self.fallback

    def _wire_components(self,registry,crop):
        for name in ('metadata','_metadata','status','predict','unavailable_reason'):
            def delegate(*args,__name=name,**kwargs):
                if __name=='unavailable_reason' and (args[0] if args else kwargs.get('crop')) in self.disabled:
                    return 'expert_disabled'
                return getattr(self._selected()[0],__name)(*args,**kwargs)
            setattr(registry,name,delegate)
        for name in ('metadata','status','predict','selective_leaf_labels'):
            def delegate(*args,__name=name,**kwargs):return getattr(self._selected()[1],__name)(*args,**kwargs)
            setattr(crop,name,delegate)
        def clear_observations():
            selected=CURRENT.get() or self.manager.active
            component=selected.components[1] if selected is not None else self.fallback[1]
            getattr(component,'clear_observations',lambda:None)()
        crop.clear_observations=clear_observations

    def _policy(self):
        return (self.settings.allow_owner_local_trial,self.settings.allow_experimental_models,
                self.settings.allow_experimental_leaf_gate,self.settings.device,accepted_reviewer_ids())

    def _write_ledger(self):
        self.ledger.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.ledger.with_suffix('.pending')
        with temporary.open('w') as stream:
            json.dump({'schema_version':1,'packages':sorted(self.revoked),
                       'disabled_packages':sorted(self.disabled)},stream)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,self.ledger)

    def _refresh_ledger(self):
        if not self.ledger.exists():return
        if self.ledger.stat().st_size>4*1024*1024:raise ValueError('Revocation ledger exceeds bound')
        value=json.loads(self.ledger.read_text())
        if (not isinstance(value,dict) or type(value.get('schema_version')) is not int
                or value['schema_version']!=1 or not isinstance(value.get('packages'),list)
                or any(not isinstance(key,str) or re.fullmatch('[0-9a-f]{64}',key) is None for key in value['packages'])):
            raise ValueError('Invalid revocation ledger')
        self.revoked.update(value['packages'])
        disabled=value.get('disabled_packages',[])
        if (not isinstance(disabled,list) or any(not isinstance(name,str)
                or re.fullmatch('[a-z][a-z0-9-]*',name) is None for name in disabled)):
            raise ValueError('Invalid durable disabled package list')
        self.disabled.update(disabled)

    def stop(self,package,*,reason='disabled'):
        """Trusted existing package-disable operation; no network entry point."""
        if not (self.trusted and self.enabled and self.guard.valid):
            raise RuntimeError('No trusted single-process revocation source')
        with self.lock:
            if self.closed:raise RuntimeError('Controlled runtime is closed')
            known={Path(name).parts[0] for value in self.generations for name in value.pins}
            if package not in known:raise ValueError('Unknown package disable target')
            self.disabled.add(package);self.epoch+=1
            current=self.manager.active
            affected=[value for value in self.generations
                      if package in {Path(name).parts[0] for name in value.pins}]
            self.revoked.update(_package_id(value.pins,package) for value in affected)
            try:self._write_ledger()
            except BaseException:
                self.blocked=True
                if current is not None:self.manager.revoke(current)
                raise
            if current is not None:self.manager.revoke(current)
            for value in affected:value.revoke()
            self.last_stop=reason

    def invalidate(self,reason):
        with self.lock:
            self.blocked=True;self.epoch+=1
            if self.manager.active is not None:self.manager.revoke(self.manager.active)
            self.last_stop=reason

    def prepare_and_publish(self,builder,*,required=False,expected_identity=None):
        with self.configuration_lock:
            return self._prepare_and_publish(builder,required=required,expected_identity=expected_identity)

    def _prepare_and_publish(self,builder,*,required=False,expected_identity=None):
        """Offline failure preserves a valid current generation only if optional."""
        with self.lock:
            if self.closed:raise RuntimeError('Controlled runtime is closed')
            prior=self.manager.active
            permitted=(not self.blocked and prior is not None and not prior.revoked.is_set()
                       and getattr(prior,'policy',None)==self._policy())
            if permitted:
                try:prior.check()
                except (OSError,ValueError,RuntimeError):permitted=False
            if required:
                self.invalidate('Required package preparation pending')
                if not isinstance(expected_identity,str) or re.fullmatch('[0-9a-f]{64}',expected_identity) is None:
                    raise ValueError('Required configuration needs an explicit complete target identity')
                self.required_identity=expected_identity
            elif not permitted:self.invalidate('Current package no longer permitted')
            preparation_epoch=self.epoch
        try:
            candidate=builder()
            if not required and permitted and candidate.root==prior.root:
                if candidate is not prior:self._discard(candidate)
                raise ValueError('Optional package preparation must use an independent directory')
        except BaseException:
            with self.lock:
                if required or not self._still_permitted(prior,permitted):
                    self.invalidate('Required package construction failed')
            raise
        try:
            # This lock covers BOTH the final epoch check AND publication.
            # stop() either wins first or revokes the newly activated version.
            with self.lock:
                if self.epoch!=preparation_epoch:raise RuntimeError('Control changed during offline preparation')
                self.publish(candidate)
        except BaseException:
            self._discard(candidate)
            with self.lock:
                if required or not self._still_permitted(prior,permitted):
                    self.invalidate('Package publication failed')
            raise
        return candidate

    def _still_permitted(self,prior,permitted):
        if not (permitted and self.manager.active is prior and not prior.revoked.is_set()
                and prior.policy==self._policy() and not self.blocked):return False
        try:prior.check()
        except (OSError,ValueError,RuntimeError):return False
        return True

    def _discard(self,candidate):
        with self.lock:return self._discard_locked(candidate)

    def _discard_locked(self,candidate):
        # Rejection is not authority to revoke another controller's object.
        if candidate not in self.prepared and candidate not in self.generations:return
        candidate.revoke();self.prepared.discard(candidate)
        root=candidate.root
        retained=[value for value in self.generations if value is not candidate and not value.closed]
        retained.extend(value for value in self.prepared if value is not candidate and not value.closed)
        if (root!=Path(self.settings.models).resolve()
                and not any(value.root==root for value in retained)):
            guard=self.root_guards.pop(root,None)
            if guard is not None:guard.close()

    def build(self,root,pins):
        with self.configuration_lock:return self._build(root,pins)

    def _build(self,root,pins):
        if not (self.enabled and self.guard.valid):raise RuntimeError(self.fallback_reason or 'Controlled runtime is closed')
        root=Path(root).resolve()
        if self.manager.active is not None and root==self.manager.active.root:
            raise ValueError('Preparation must use an independent directory')
        guard=self.root_guards.get(root)
        created=guard is None
        if created:
            guard=ProcessGuard(root)
            if not guard.valid:raise RuntimeError('Another process controls this model root')
        try:candidate=Generation(root,pins,scope=self.manager.scope,bundle_module=model_bundle)
        except BaseException:
            if created:guard.close()
            raise
        try:
            self._refresh_ledger()
            if {Path(name).parts[0] for name in candidate.pins} & self.disabled:
                raise ValueError('Package remains disabled by current durable authorization')
            if any(_package_id(candidate.pins,prefix) in self.revoked
                   for prefix in {Path(name).parts[0] for name in candidate.pins}):
                raise ValueError('Revoked package cannot be prepared for reuse')
            candidate.policy=self._policy()
            candidate.components=self._components(replace(self.settings,models=root),True)
            token=ACTIVE.set(self);loading=LOADING.set(True)
            try:
                with candidate.context(),owner_trial.owner_trial_context(candidate.components[0].settings):
                    from ml.agrivision_ml.inference import Predictor
                    registry,crop=candidate.components
                    for package in sorted({Path(name).parts[0] for name in pins}):
                        directory=root/package
                        read=model_bundle.read_bundle(directory,for_prediction=True)
                        metadata=read.metadata
                        if metadata.get('task') not in {None,'crop_identification','disease_classification'}:
                            raise ValueError('This immutable runtime only admits classification packages')
                        permitted=(crop.metadata() if package=='crop-identification' else registry.metadata(package))
                        if permitted is None:raise ValueError('Package preparation not permitted')
                        options={}
                        if package=='crop-identification' and self.settings.allow_experimental_leaf_gate:
                            if not self.settings.allow_experimental_models:
                                raise ValueError('Selective leaf routing requires explicit experimental-model opt-in')
                            options['allow_experimental_leaf_gate']=True
                        predictor=Predictor(directory,self.settings.device,_bundle_read=read,**options)
                        configure=getattr(predictor,'_configured_ood',None)
                        if configure is not None:configure()
                        if package=='crop-identification':crop._cache=(read.identity,predictor)
                        else:registry.cache[package]=(read.identity,predictor)
            finally:LOADING.reset(loading);ACTIVE.reset(token)
        except BaseException:
            candidate.revoke()
            if created:guard.close()
            raise
        self.root_guards[root]=guard
        self.prepared.add(candidate)
        return candidate

    def publish(self,candidate):
        with self.configuration_lock:
            try:return self._publish(candidate)
            except BaseException:
                if self.manager.active is not candidate:self._discard(candidate)
                with self.lock:
                    active=self.manager.active
                    if active is not None and active.policy!=self._policy():
                        self.invalidate('Current authorization changed during failed publication')
                raise

    def _publish(self,candidate):
        with self.lock:
            self._refresh_ledger()
            if self.closed or not (self.enabled and self.guard.valid):
                raise RuntimeError('No active controlled runtime')
            if candidate not in self.prepared and candidate not in self.generations:
                raise ValueError('Candidate was not prepared by this runtime')
            if candidate.scope!=self.manager.scope or candidate.controller not in {None,self.manager}:
                raise ValueError('Candidate scope/controller mismatch')
            if candidate.policy!=self._policy():
                raise ValueError('Prepared authorization differs from current policy')
            if self.required_identity is not None and candidate.identity!=self.required_identity:
                raise ValueError('Required package identity mismatch')
            if {Path(name).parts[0] for name in candidate.pins} & self.disabled:
                raise ValueError('Disabled package cannot be activated or rolled back')
            for prefix in {Path(name).parts[0] for name in candidate.pins}:
                if _package_id(candidate.pins,prefix) in self.revoked:
                    raise ValueError('Revoked package identity')
            def validate(value):
                token=ACTIVE.set(self)
                loading=LOADING.set(True)
                try:
                    registry,crop=value.components
                    with owner_trial.owner_trial_context(registry.settings):
                        # Original eligibility/reviewer/flags/OOD validation, never quality promotion.
                        if crop.metadata() is None:raise ValueError('Crop package not permitted')
                        for prefix in {Path(name).parts[0] for name in value.pins}:
                            if prefix!='crop-identification' and registry.metadata(prefix) is None:
                                raise ValueError('Expert package not permitted: '+prefix)
                finally:LOADING.reset(loading);ACTIVE.reset(token)
            # Reject a bad optional candidate before activate() can clear the
            # still-authorized active slot. All validation remains mandatory.
            with candidate.context():validate(candidate)
            self.manager.activate(candidate,lambda _value:None)
            if candidate not in self.generations:self.generations.append(candidate)
            self.prepared.discard(candidate)
            self.fallback=self._components(replace(self.settings,models=candidate.root),False)
            self.epoch+=1;self.blocked=False
            self.required_identity=None  # Pending target consumed, not a permanent pin.

    def rollback(self,candidate):
        if candidate.revoked.is_set():raise ValueError('Revoked generation cannot roll back')
        self.publish(candidate)

    @contextmanager
    def evaluation_scope(self):
        """Same admission/epoch fence for an authorized non-persistent replay."""
        with self.lock:
            self._refresh_ledger()
            if self.blocked:raise RuntimeError('Model configuration pending')
            epoch=self.epoch;policy=self._policy()
            generation=self.manager.active if self.enabled and self.guard.valid else None
            if generation is not None and generation.policy!=policy:
                self.invalidate('Authorization changed');raise RuntimeError('Authorization changed')
        token=ACTIVE.set(self)
        lease=IntegrityLease(self.fallback[0].settings.models)
        lease.__enter__()
        state={'lease':lease,'packages':set()}
        request_token=REQUEST.set(state)
        try:
            with (self.manager.use() if generation is not None else nullcontext()),owner_trial.owner_trial_context(self.settings,purpose='joint-evaluation'):
                with owner_trial.owner_trial_binding(self._selected()[0].settings):yield state
            with self.lock:
                self._refresh_ledger()
                if self.epoch!=epoch or policy!=self._policy() or state['packages'] & self.revoked:
                    raise RuntimeError('Evaluation invalidated before publication')
                if generation is not None:
                    if any(_package_id(generation.pins,prefix) in self.revoked
                           for prefix in {Path(name).parts[0] for name in generation.pins}):
                        self.manager.revoke(generation);raise RuntimeError('Evaluation generation revoked')
                    self.manager.commit(generation,lambda:None)
        finally:
            REQUEST.reset(request_token);lease.__exit__(None,None,None);ACTIVE.reset(token)

    def read(self,directory,original,kwargs):
        directory=Path(directory).resolve()
        package=directory.name
        generation=CURRENT.get();request=REQUEST.get()
        if (self.blocked or package in self.disabled) and not LOADING.get():raise ValueError('Package disabled or pending')
        if generation is not None:
            return generation.read_bundle(directory)
        if request is not None:
            for filename in ('metadata.json','bundle.json','weights.pt'):
                path=directory/filename
                if path.is_file():request['lease'].digest(path,_full_sha)
        result=original(directory,**{**kwargs,'verify_legacy':True})
        kind='legacy' if result.identity[0]=='legacy-full-sha' else 'v2'
        identity=_identity_id(package,kind,result.identity[1],result.identity[2])
        if identity in self.revoked:raise ValueError('Revoked package cannot use full-verification fallback')
        if request is not None:request['packages'].add(identity)
        return result

    async def dispatch(self,request,call_next):
        token=ACTIVE.set(self)
        try:
            inference=(request.method=='POST' and (request.url.path=='/api/crop-recognition'
                       or re.fullmatch(r'/api/cases(?:/[^/]+/(?:images(?:/[^/]+/(?:crop|retry))?|retry))?',request.url.path)))
            if not inference:
                with owner_trial.owner_trial_binding(self.fallback[0].settings):
                    return await call_next(request)
            start=time.perf_counter_ns()
            with self.lock:
                try:self._refresh_ledger()
                except (OSError,ValueError):
                    self.invalidate('Revocation source unreadable')
                    return JSONResponse({'detail':'Model authorization unavailable'},503)
                if self.blocked:return JSONResponse({'detail':'Model configuration pending; no old result committed'},503)
                epoch=self.epoch;policy=self._policy()
                generation=self.manager.active if self.enabled and self.guard.valid else None
                if generation is not None and generation.policy!=policy:
                    self.invalidate('Authorization changed');return JSONResponse({'detail':'Model authorization changed'},409)
            try:transaction=StagedDatabase(self.app.state.store.persistent)
            except (SnapshotLimitError,OSError):
                return JSONResponse({'detail':'Bounded result staging unavailable; no model request was run'},503)
            lease=IntegrityLease(self.fallback[0].settings.models)
            lease.__enter__()
            state={'lease':lease,'packages':set()};state_token=REQUEST.set(state)
            try:
                scope=self.manager.use() if generation is not None else nullcontext()
                with scope,transaction.context():
                    pre_ms=(time.perf_counter_ns()-start)/1e6
                    if self.on_timing:self.on_timing('pre_ms',pre_ms)
                    with owner_trial.owner_trial_binding(self._selected()[0].settings):
                        response=await call_next(request)
                        parts=[];length=0
                        async for chunk in response.body_iterator:
                            length+=len(chunk)
                            if length>8*1024*1024:raise ValueError('Model response exceeds bounded staging')
                            parts.append(chunk)
                        content=b''.join(parts)
                        if response.status_code<400:
                            payload=json.loads(content)
                            if payload.get('model_version') and payload.get('status') in {'identified','uncertain'}:
                                selected=self._selected()
                                metadata=(selected[1].metadata() if request.url.path=='/api/crop-recognition'
                                          else selected[0].metadata((payload.get('routing') or {}).get('crop_id') or payload.get('crop')))
                                if metadata is None or metadata.get('version')!=payload['model_version']:
                                    raise RuntimeError('Stored or computed prediction no longer has an allowed package')
                result=Response(content,status_code=response.status_code,headers=dict(response.headers),media_type=response.media_type)
                if response.status_code<400:
                    with self.lock:
                        try:self._refresh_ledger()
                        except (ValueError,OSError):
                            self.invalidate('Revocation source unreadable before commit');raise
                        if self.epoch!=epoch or self._policy()!=policy:
                            if self._policy()!=policy:self.invalidate('Authorization changed before commit')
                            raise RuntimeError('Model revoked before commit')
                        if state['packages'] & self.revoked:raise RuntimeError('Package revoked before commit')
                        if generation is not None and any(_package_id(generation.pins,prefix) in self.revoked
                            for prefix in {Path(name).parts[0] for name in generation.pins}):
                            self.manager.revoke(generation);raise RuntimeError('Package revoked before commit')
                        if generation is not None:self.manager.commit(generation,transaction.publish)
                        else:transaction.publish()
                        if transaction.finalization_errors:
                            LOGGER.warning('Committed result has nontransactional finalization failures: %s',transaction.finalization_errors)
                return result
            except CommitOutcomeUnknown:
                return JSONResponse({'detail':'Commit outcome unavailable; inspect the existing record before retrying'},503)
            except sqlite3.Error:
                if transaction.committed:
                    LOGGER.exception('Committed SQL result has a cleanup failure')
                    return result
                return JSONResponse({'detail':'Result persistence unavailable; no prediction was committed'},503)
            except (RuntimeError,ValueError,OSError,StaleTransaction):
                if transaction.committed:
                    LOGGER.exception('Committed result cleanup failed; retain committed response and files')
                    return result
                return JSONResponse({'detail':'Model or record changed; no prediction was committed'},409)
            finally:
                def cleanup(callback):
                    try:callback()
                    except Exception:LOGGER.exception('Request finalizer failed; committed state is unchanged')
                if self.on_timing:
                    cleanup(lambda:self.on_timing('verification',{'request_full_hashes':lease.stats['full_hashes'],
                        'request_proof_reuses':lease.stats['immutable_proof_reuses'],
                        'generation_full_hashes':generation.lease.stats['full_hashes'] if generation is not None else None,
                        'pool_used':generation is not None}))
                REQUEST.reset(state_token)
                # Close fresh request-only file proofs even in full-verification fallback.
                cleanup(lambda:lease.__exit__(None,None,None))
                cleanup(transaction.close)
        finally:ACTIVE.reset(token)

    def close(self):
        with self.configuration_lock,self.lock:
            self.closed=True;self.enabled=False;self.blocked=True;self.epoch+=1
            for generation in set(self.generations)|self.prepared:generation.revoke()
            self.prepared.clear()
            self.fallback[0].cache.clear();self.fallback[1]._cache=None
            for guard in self.root_guards.values():guard.close()


def _full_sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
