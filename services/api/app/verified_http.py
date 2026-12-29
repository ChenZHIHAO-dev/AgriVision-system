"""Default-off single-process local runtime with transactional model publication.

No HTTP management routes. The trusted in-process control methods are the ONLY
write/revoke path while immutable generations hold package handles. If that
contract or the single-process Windows guard is absent, use complete per-request
verification and no cross-request observation/proof reuse.
"""
from contextlib import contextmanager, nullcontext, ExitStack
from contextvars import ContextVar
import ctypes
import asyncio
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
METADATA_STATE=ContextVar('verified_metadata_state',default=None)
_INSTALLED=False
LOGGER=logging.getLogger(__name__)

class SessionRevoked(RuntimeError):
    pass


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


class ControlledRequestBoundary:
    """Never inherit a finished request's transaction or generation context.

    Installed outside account middleware only for the explicitly enabled Linux
    controller. Background work cannot become another request's authority.
    """
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']!='http':return await self.app(scope,receive,send)
        from .request_transaction import CURRENT as transaction_current
        variables=(transaction_current,CURRENT,ACTIVE,REQUEST,LOADING,METADATA_STATE)
        values=(None,None,None,None,False,None)
        tokens=[variable.set(value) for variable,value in zip(variables,values)]
        try:return await self.app(scope,receive,send)
        finally:
            for variable,token in reversed(list(zip(variables,tokens))):variable.reset(token)


class VerifiedHTTPRuntime:
    def __init__(self,app,settings,*,trusted_control=False,worker_count=None,ledger=None,on_timing=None,
                 platform_backend='windows',model_reuse=None,reuse_observations=None,bounded_experts=False):
        if type(bounded_experts) is not bool:raise ValueError('Explicit bounded expert flag required')
        if bounded_experts and not (platform_backend=='linux-sealed' and model_reuse is True):
            raise ValueError('Bounded expert catalog requires explicit Linux model reuse')
        self.bounded_experts=bounded_experts
        self.inference_gate=asyncio.Lock()
        install_hooks()
        if platform_backend not in {'windows','linux-sealed'}:raise ValueError('Unknown immutable backend')
        if model_reuse is not None and type(model_reuse) is not bool:raise ValueError('Explicit model reuse flag required')
        if reuse_observations is not None and type(reuse_observations) is not bool:raise ValueError('Explicit observation flag required')
        self.app,self.settings=app,settings
        self.linux=platform_backend=='linux-sealed'
        self.model_reuse=(model_reuse is True) if self.linux else model_reuse is not False
        self.reuse_observations=(reuse_observations is True and self.model_reuse) if self.linux else reuse_observations is not False
        self.lock=RLock();self.epoch=0;self.blocked=False;self.disabled=set();self.closed=False
        self.configuration_lock=RLock()
        self.required_identity=None
        self.guard=self._new_guard(settings.models)
        self.root_guards={Path(settings.models).resolve():self.guard}
        self.trusted=trusted_control is True
        self.enabled=bool(self.trusted and worker_count==1 and os.environ.get('WEB_CONCURRENCY','1')=='1'
                          and self.guard.valid and ((settings.admin_field_trial_enabled is True
                          and settings.recognition_concurrency==1 and not settings.allow_owner_local_trial)
                          if self.linux else settings.allow_owner_local_trial is True))
        self.fallback_reason=None if self.enabled else 'No trusted single-process immutable control contract'
        if not self.enabled:self.guard.close()
        self.manager=GenerationManager('authenticated-admin-field-trial' if self.linux else 'loopback-admin-http')
        self.ledger=Path(ledger or settings.runtime/'revoked-packages.json')
        self.revoked=set()
        try:self._refresh_ledger()
        except (ValueError,OSError):
            self.enabled=False;self.blocked=True;self.guard.close()
            self.fallback_reason='Revocation source unreadable; explicit repair required'
        self.on_timing=on_timing;self.generations=[];self.prepared=set()
        self.observed_packages={};self.metrics={'full_bundle_reads':0,'snapshot_reads':0}
        self._registry_class=type(app.state.registry)
        self._crop_class=crop_recognition.CropRecognizer
        self._knowledge=app.state.chat.knowledge
        self.fallback=self._components(settings,False)
        self._wire_components(app.state.registry,app.state.crop_recognizer)
        app.state.verified_runtime=self
        if self.linux and self.enabled:
            app.add_middleware(ControlledRequestBoundary)
            original_logout=app.state.auth.logout
            def ordered_logout(token):
                with self.lock:return original_logout(token)
            app.state.auth.logout=ordered_logout

    def _new_guard(self,root):
        if self.linux:
            from .linux_verified_generation import LinuxProcessGuard
            return LinuxProcessGuard(root,self.settings.runtime)
        return ProcessGuard(root)

    @contextmanager
    def _binding(self,settings):
        if self.linux:
            # Account middleware owns request authorization. Do not manufacture
            # an administrator context for anonymous/public/read-only traffic.
            from .admin_field_trial import admin_trial_active
            policy=self.app.state.field_trial
            if admin_trial_active(self.settings):
                with policy.bind_models(settings):yield
            else:yield
        else:
            with owner_trial.owner_trial_binding(settings):yield

    @contextmanager
    def _loading_context(self,settings):
        if self.linux:
            # This is private trusted preparation, never request authorization.
            with self.app.state.field_trial.context(),self._binding(settings):yield
        else:
            with owner_trial.owner_trial_context(settings):yield

    def _components(self,settings,cached):
        registry=self._registry_class(settings,self._knowledge)
        crop=(CachedCropRecognizer(settings,identity_provider=lambda:CURRENT.get().identity if CURRENT.get() else None,
                                   scoped_only=self.linux)
              if cached and self.reuse_observations else self._crop_class(settings))
        return registry,crop

    def _selected(self):
        generation=CURRENT.get()
        return generation.components if generation is not None else self.fallback

    def _wire_components(self,registry,crop):
        for name in ('metadata','_metadata','status','predict','unavailable_reason'):
            def delegate(*args,__name=name,**kwargs):
                if __name=='unavailable_reason' and (args[0] if args else kwargs.get('crop')) in self.disabled:
                    return 'expert_disabled'
                selected=self._selected()[0]
                generation=CURRENT.get()
                if self.bounded_experts and __name=='predict' and generation is not None:
                    wanted=args[0] if args else kwargs.get('crop')
                    # Native metadata/admission is checked again in predict().
                    if selected.metadata(wanted) is not None:
                        generation.ensure_expert(wanted,self.settings.device)
                if self.linux and __name=='predict' and CURRENT.get() is None:
                    wanted=args[0] if args else kwargs.get('crop')
                    for other in list(selected.cache):
                        if other!=wanted:selected.cache.pop(other)
                return getattr(selected,__name)(*args,**kwargs)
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
                self.settings.allow_experimental_leaf_gate,self.settings.device,accepted_reviewer_ids(),
                self.settings.admin_field_trial_enabled,self.settings.admin_field_trial_admin_ids,
                self.settings.admin_field_trial_hosts,self.settings.admin_field_trial_trust_loopback_proxy,
                self.settings.admin_password_hash,self.model_reuse,self.reuse_observations,self.bounded_experts)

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

    def _check_active_authority(self):
        current=self.manager.active
        if current is not None and (any(_package_id(current.pins,p) in self.revoked
            for p in {Path(n).parts[0] for n in current.pins})
            or {Path(n).parts[0] for n in current.pins} & self.disabled):
            self.invalidate('Current package revoked or disabled')

    def _session(self,request):
        bearer=request.headers.get('authorization','')
        token=bearer[7:] if bearer.startswith('Bearer ') else ''
        viewer=self.app.state.auth.verify(token) if token else None
        if not self.app.state.field_trial.authorized(viewer):return None
        return viewer,hashlib.sha256(token.encode()).hexdigest()

    def observation_scope(self,case_id,image_id):
        state=REQUEST.get()
        if not (self.linux and self.enabled and self.model_reuse and self.reuse_observations
                and CURRENT.get() is not None and state and state.get('auth_scope') and image_id):
            return nullcontext()
        from .crop_recognition_cache import observation_scope
        return observation_scope((*state['auth_scope'],case_id,image_id))

    def stop(self,package,*,reason='disabled'):
        """Trusted existing package-disable operation; no network entry point."""
        if not (self.trusted and self.enabled and self.guard.valid):
            raise RuntimeError('No trusted single-process revocation source')
        with self.lock:
            if self.closed:raise RuntimeError('Controlled runtime is closed')
            known={Path(name).parts[0] for value in self.generations for name in value.pins}
            known.update(self.observed_packages)
            if package not in known:raise ValueError('Unknown package disable target')
            self.disabled.add(package);self.epoch+=1
            current=self.manager.active
            affected=[value for value in self.generations
                      if package in {Path(name).parts[0] for name in value.pins}]
            self.revoked.update(_package_id(value.pins,package) for value in affected)
            self.revoked.update(self.observed_packages.get(package,set()))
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
        if not isinstance(candidate,Generation):return
        if candidate not in self.prepared and candidate not in self.generations:return
        candidate.revoke();self.prepared.discard(candidate)
        root=candidate.root
        retained=[value for value in self.generations if value is not candidate and not value.closed]
        retained.extend(value for value in self.prepared if value is not candidate and not value.closed)
        if (root!=Path(self.settings.models).resolve()
                and not any(value.root==root for value in retained)):
            guard=self.root_guards.pop(root,None)
            if guard is not None and guard is not self.guard:guard.close()

    def build(self,root,pins):
        with self.configuration_lock:return self._build(root,pins)

    def _build(self,root,pins):
        if not (self.enabled and self.guard.valid):raise RuntimeError(self.fallback_reason or 'Controlled runtime is closed')
        if self.linux:
            if not self.model_reuse:raise RuntimeError('Model reuse is explicitly disabled')
            if any(not value.closed for value in [*self.generations,*self.prepared]):
                raise RuntimeError('Retire the previous generation through required replacement before loading')
            # A previous full-verification phase must not remain resident beside
            # a newly loaded immutable generation.
            self.fallback[0].cache.clear();self.fallback[1]._cache=None
        root=Path(root).resolve()
        if self.manager.active is not None and root==self.manager.active.root:
            raise ValueError('Preparation must use an independent directory')
        guard=self.guard if self.linux else self.root_guards.get(root)
        created=guard is None
        if created:
            guard=self._new_guard(root)
            if not guard.valid:raise RuntimeError('Another process controls this model root')
        try:
            if self.linux:
                from .linux_verified_generation import LinuxGeneration
                candidate=LinuxGeneration(root,pins,scope=self.manager.scope,bundle_module=model_bundle,bounded_experts=self.bounded_experts)
            else:candidate=Generation(root,pins,scope=self.manager.scope,bundle_module=model_bundle)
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
                with candidate.context(),self._loading_context(candidate.components[0].settings):
                    from ml.agrivision_ml.inference import Predictor
                    registry,crop=candidate.components
                    if self.bounded_experts:
                        # Finish native catalog admission before creating any
                        # sealed weight or invoking the M2 loader.
                        for package in sorted({Path(name).parts[0] for name in pins}):
                            directory=root/package
                            metadata=model_bundle.read_bundle(directory,for_prediction=True).metadata
                            if metadata.get('task') not in {None,'crop_identification','disease_classification'}:
                                raise ValueError('This immutable runtime only admits classification packages')
                            permitted=(crop.metadata() if package=='crop-identification' else registry.metadata(package))
                            if permitted is None:raise ValueError('Package preparation not permitted')
                    for package in sorted({Path(name).parts[0] for name in pins}):
                        directory=root/package
                        read=model_bundle.read_bundle(directory,for_prediction=True)
                        metadata=read.metadata
                        if metadata.get('task') not in {None,'crop_identification','disease_classification'}:
                            raise ValueError('This immutable runtime only admits classification packages')
                        permitted=(crop.metadata() if package=='crop-identification' else registry.metadata(package))
                        if permitted is None:raise ValueError('Package preparation not permitted')
                        if self.bounded_experts and package!='crop-identification':continue
                        options={}
                        if package=='crop-identification' and self.settings.allow_experimental_leaf_gate:
                            if not self.settings.allow_experimental_models:
                                raise ValueError('Selective leaf routing requires explicit experimental-model opt-in')
                            options['allow_experimental_leaf_gate']=True
                        predictor=(candidate.load_predictor(directory,self.settings.device,**options) if self.linux
                                   else Predictor(directory,self.settings.device,_bundle_read=read,**options))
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
            if not isinstance(candidate,Generation):raise ValueError('Candidate was not prepared by this runtime')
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
                    with self._loading_context(registry.settings):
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
            if self.linux:
                self.generations=self.generations[-8:]
                for old_root,guard in list(self.root_guards.items()):
                    if old_root not in {Path(self.settings.models).resolve(),candidate.root}:
                        self.root_guards.pop(old_root)
                        if guard is not self.guard:guard.close()

    def rollback(self,candidate):
        if self.linux:
            if candidate not in self.generations:raise ValueError('Unknown rollback generation')
            with self.lock:
                self._refresh_ledger()
                prefixes={Path(name).parts[0] for name in candidate.pins}
                if prefixes & self.disabled or any(_package_id(candidate.pins,p) in self.revoked for p in prefixes):
                    raise ValueError('Revoked or disabled package cannot roll back')
            return self.prepare_and_publish(lambda:self.build(candidate.root,candidate.pins),
                required=True,expected_identity=candidate.identity)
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
        metadata_state=METADATA_STATE.get()
        if metadata_state is not None and metadata_state['unavailable']:
            raise ValueError('Controlled model capabilities unavailable')
        directory=Path(directory).resolve()
        package=directory.name
        generation=CURRENT.get();request=REQUEST.get()
        if (self.blocked or package in self.disabled) and not LOADING.get():raise ValueError('Package disabled or pending')
        if generation is not None:
            self.metrics['snapshot_reads']+=1
            try:
                return generation.read_bundle(directory,**kwargs) if self.linux else generation.read_bundle(directory)
            except (RuntimeError,ValueError,OSError):
                if metadata_state is None:raise
                metadata_state['unavailable']=True
                self.invalidate('Controlled metadata proof unavailable')
                # Native metadata validators treat ValueError as unavailable.
                raise ValueError('Controlled model capabilities unavailable') from None
        if request is not None and not self.linux:
            for filename in ('metadata.json','bundle.json','weights.pt'):
                path=directory/filename
                if path.is_file():request['lease'].digest(path,_full_sha)
        result=original(directory,**{**kwargs,'verify_legacy':True})
        self.metrics['full_bundle_reads']+=1
        kind='legacy' if result.identity[0]=='legacy-full-sha' else 'v2'
        identity=_identity_id(package,kind,result.identity[1],result.identity[2])
        if identity in self.revoked:raise ValueError('Revoked package cannot use full-verification fallback')
        self.observed_packages.setdefault(package,set()).add(identity)
        if request is not None:request['packages'].add(identity)
        return result

    async def _metadata_response(self,request,call_next):
        """Only this read-only route observes model capabilities.

        A lost proof closes model readiness while leaving account/record APIs
        available. The handler executes once; no write or model call is retried.
        """
        state={'unavailable':False};token=METADATA_STATE.set(state)
        contexts=ExitStack();response=None
        def unavailable():
            state['unavailable']=True
            self.invalidate('Controlled metadata proof unavailable')
        def close_contexts():
            try:contexts.close()
            except (RuntimeError,ValueError,OSError):unavailable()
        try:
            with self.lock:
                try:
                    self._refresh_ledger();self._check_active_authority()
                    generation=self.manager.active if self.model_reuse else None
                    if self.blocked or not self.guard.valid:unavailable()
                    elif self.model_reuse:
                        if generation is None or generation.policy!=self._policy():unavailable()
                        else:
                            try:contexts.enter_context(generation.context())
                            except (RuntimeError,ValueError,OSError):unavailable()
                except (RuntimeError,ValueError,OSError):unavailable()
            with self._binding(self._selected()[0].settings):
                response=await call_next(request)
                chunks=[];length=0
                async for chunk in response.body_iterator:
                    length+=len(chunk)
                    if length>8*1024*1024:raise ValueError('Metadata response exceeds bound')
                    chunks.append(chunk)
            # Exit/read-proof verification precedes exposing readiness.
            close_contexts()
            payload=json.loads(b''.join(chunks))
            if state['unavailable']:
                for row in payload.get('models',[]):
                    row.update(ready=False,classes=0,labels=[],label_names={},version=None)
                payload.setdefault('crop_recognition',{}).update(ready=False,labels=[],label_names={},version=None)
                payload.setdefault('admin_field_trial',{}).update(leaf_declaration_allowed=False,crops=[])
                payload['auto_routing']=False
            headers={k:v for k,v in response.headers.items() if k.lower() not in {'content-length','content-type'}}
            return JSONResponse(payload,status_code=response.status_code,headers=headers)
        finally:
            close_contexts();METADATA_STATE.reset(token)

    async def dispatch(self,request,call_next):
        inference=(request.method=='POST' and (request.url.path=='/api/crop-recognition'
                   or re.fullmatch(r'/api/cases(?:/[^/]+/(?:images(?:/[^/]+/(?:crop|retry))?|retry))?',request.url.path)))
        if self.bounded_experts and inference:
            if self.inference_gate.locked():return JSONResponse({'detail':'Recognition is busy; retry later'},429)
            async with self.inference_gate:return await self._dispatch(request,call_next)
        return await self._dispatch(request,call_next)

    async def _dispatch(self,request,call_next):
        token=ACTIVE.set(self)
        try:
            inference=(request.method=='POST' and (request.url.path=='/api/crop-recognition'
                       or re.fullmatch(r'/api/cases(?:/[^/]+/(?:images(?:/[^/]+/(?:crop|retry))?|retry))?',request.url.path)))
            if not inference:
                if self.linux:
                    if request.method=='GET' and request.url.path=='/api/meta':
                        return await self._metadata_response(request,call_next)
                    # Auth, health, records and feedback do not depend on model
                    # generations. In particular, never reinterpret a completed
                    # logout/feedback write as a later model-proof failure.
                    with self._binding(self.fallback[0].settings):
                        return await call_next(request)
                with self._binding(self.fallback[0].settings):return await call_next(request)
            start=time.perf_counter_ns()
            session=self._session(request) if self.linux else None
            if self.linux and session is None:
                # Preserve native 401/403 and its authentication-before-body order.
                if getattr(request.state,'viewer',None) is not None:
                    return JSONResponse({'detail':'登录已过期，请重新登录'},401,headers={'WWW-Authenticate':'Bearer'})
                return await call_next(request)
            with self.lock:
                try:self._refresh_ledger()
                except (OSError,ValueError):
                    self.invalidate('Revocation source unreadable')
                    return JSONResponse({'detail':'Model authorization unavailable'},503)
                self._check_active_authority()
                if self.blocked:return JSONResponse({'detail':'Model configuration pending; no old result committed'},503)
                epoch=self.epoch;policy=self._policy()
                generation=self.manager.active if self.enabled and self.guard.valid and self.model_reuse else None
                if self.linux and self.enabled and self.model_reuse and generation is None:
                    return JSONResponse({'detail':'Controlled model generation not prepared'},503)
                if generation is not None and generation.policy!=policy:
                    self.invalidate('Authorization changed');return JSONResponse({'detail':'Model authorization changed'},409)
            try:transaction=StagedDatabase(self.app.state.store.persistent)
            except (SnapshotLimitError,OSError):
                return JSONResponse({'detail':'Bounded result staging unavailable; no model request was run'},503)
            lease=IntegrityLease(self.fallback[0].settings.models)
            lease.__enter__()
            state={'lease':lease,'packages':set(),'auth_scope':(session[0]['id'],session[1]) if session else None};state_token=REQUEST.set(state)
            try:
                scope=self.manager.use() if generation is not None else nullcontext()
                with scope,transaction.context():
                    pre_ms=(time.perf_counter_ns()-start)/1e6
                    if self.on_timing:self.on_timing('pre_ms',pre_ms)
                    with self._binding(self._selected()[0].settings):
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
                        if self.linux and self._session(request)!=session:
                            raise SessionRevoked('Administrator session no longer authorized')
                        if state['packages'] & self.revoked:raise RuntimeError('Package revoked before commit')
                        if generation is not None and any(_package_id(generation.pins,prefix) in self.revoked
                            for prefix in {Path(name).parts[0] for name in generation.pins}):
                            self.manager.revoke(generation);raise RuntimeError('Package revoked before commit')
                        if generation is not None:self.manager.commit(generation,transaction.publish)
                        else:transaction.publish()
                        if transaction.durable_finalization_errors:
                            return JSONResponse({'detail':{'message':'病例已保存，留存归档待核对；请读取病例，不要重复上传',
                                'case_id':payload.get('id'),'case_persisted':True,'collection_archive_pending':True}},503)
                        if transaction.finalization_errors:
                            LOGGER.warning('Committed result has nontransactional finalization failures: %s',transaction.finalization_errors)
                return result
            except SessionRevoked:
                return JSONResponse({'detail':'登录已过期，请重新登录'},401,headers={'WWW-Authenticate':'Bearer'})
            except CommitOutcomeUnknown:
                return JSONResponse({'detail':'Commit outcome unavailable; inspect the existing record before retrying'},503)
            except sqlite3.Error:
                if transaction.committed:
                    LOGGER.exception('Committed SQL result has a cleanup failure')
                    return result
                return JSONResponse({'detail':'Result persistence unavailable; no prediction was committed'},503)
            except (RuntimeError,ValueError,OSError,StaleTransaction) as error:
                if transaction.committed:
                    LOGGER.exception('Committed result cleanup failed; retain committed response and files')
                    return result
                if self.linux and generation is not None and not isinstance(error,StaleTransaction):
                    self.invalidate('Controlled generation proof unavailable')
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
                if self.linux:
                    def reconcile():
                        trial=self.app.state.field_trial
                        with trial.context():trial.reconcile_retention(self.app.state.store,owner='u_'+session[0]['id'])
                    cleanup(reconcile)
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
