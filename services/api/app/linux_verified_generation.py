"""Linux adapter for the existing generation/commit controller, never an authority.

Sources are offline preparation inputs. Active authority is the complete pin set
published through the trusted controller. Direct edits to an active source are
forbidden; namespace/stat checks are additional alarms, not content proofs.
Models consume kernel-sealed verified streams once; raw weight snapshots are
released immediately. There is no mutable-path or mtime-based content cache.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import Event, RLock
from types import SimpleNamespace

from .linux_sealed_artifact import SealedArtifact
from .verified_generation import CURRENT, Generation


class LinuxSourceWatch:
    """Fail closed on any watched source mutation or lost event proof.

    This is a namespace/control alarm. Kernel-sealed load material and loaded
    content pins remain the actual immutable input proof.
    """
    def __init__(self,paths):
        import ctypes
        self.fd=None;self.invalid=False;self.lock=RLock()
        libc=ctypes.CDLL(None,use_errno=True)
        libc.inotify_init1.argtypes=[ctypes.c_int];libc.inotify_init1.restype=ctypes.c_int
        libc.inotify_add_watch.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32]
        libc.inotify_add_watch.restype=ctypes.c_int
        fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
        if fd<0:raise OSError(ctypes.get_errno(),'No trustworthy Linux source event channel')
        self.fd=fd
        try:
            # modify, attrib, close-write, create/delete/move, self loss/unmount;
            # queue overflow and ignored-watch records also cause check failure.
            mask=0x2|0x4|0x8|0x40|0x80|0x100|0x200|0x400|0x800|0x2000
            for path in paths:
                if libc.inotify_add_watch(fd,os.fsencode(path),mask)<0:
                    raise OSError(ctypes.get_errno(),'Source watch unavailable')
        except BaseException:self.close();raise
    def check(self):
        # Reading inotify consumes events. Serialize that destructive read and
        # invalidation with every other check and close, including commit checks.
        with self.lock:
            if self.fd is None or self.invalid:raise RuntimeError('Source event proof unavailable')
            try:changed=os.read(self.fd,65536)
            except BlockingIOError:return
            except OSError:self.invalid=True;raise
            if changed:
                self.invalid=True
                raise RuntimeError('Controlled source mutation detected; explicit revalidation required')
    def close(self):
        with self.lock:
            self.invalid=True
            if self.fd is not None:os.close(self.fd);self.fd=None


class LinuxProcessGuard:
    def __init__(self,root,private_runtime):
        self.fd=None;self.pid=os.getpid()
        if sys.platform!='linux':return
        import fcntl
        self.fcntl=fcntl
        from .field_trial import no_links
        folder=no_links(Path(private_runtime))
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        if folder.stat().st_uid!=os.geteuid() or folder.stat().st_mode & 0o077:
            raise ValueError('Single-process guard requires an owned private runtime')
        # One controller per private service runtime, including across model
        # directory upgrades. A different root cannot create a second worker.
        name='verified-linux-single-worker.lock'
        fd=os.open(folder/name,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        try:
            info=os.fstat(fd)
            if info.st_uid!=os.geteuid() or info.st_mode & 0o077 or info.st_nlink!=1:
                raise ValueError('Unsafe process guard file')
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.fd=fd
        except BaseException:
            os.close(fd)
            raise
    @property
    def valid(self):return self.fd is not None and self.pid==os.getpid()
    def close(self):
        if self.fd is not None:
            os.close(self.fd);self.fd=None


class LinuxGeneration(Generation):
    def __init__(self,root,pins,*,scope,bundle_module,bounded_experts=False):
        if sys.platform!='linux':raise RuntimeError('Linux sealing unsupported')
        self.root=bundle_module._directory(root).resolve(strict=True)
        if not scope or not isinstance(scope,str) or not pins:raise ValueError('Explicit scope and complete pins required')
        self.scope,self.bundle_module=scope,bundle_module
        self.pins=dict(pins)
        packages={Path(n).parts[0] for n in pins}
        self.bounded_experts=bounded_experts is True
        supported={'crop-identification','tomato','cucumber','maize','peanut','wheat'}
        if ('crop-identification' not in packages
            or (not self.bounded_experts and len(packages)>2)
            or (self.bounded_experts and not packages <= supported)):
            raise ValueError('Linux residence is bounded to M2 plus one expert')
        self.contents,self.reads,self.sealed,self.source_stats={},{},{},{}
        self.lock,self.revoked=RLock(),Event()
        self.users=0;self.closed=False;self.controller=None
        self.lease=SimpleNamespace(stats={'full_hashes':0,'immutable_proof_reuses':0,'calls':0})
        self.watch=None
        try:
            self.watch=LinuxSourceWatch([self.root,*[self.root/name for name in sorted(packages)]])
            for name,expected in sorted(self.pins.items()):
                if (not isinstance(name,str) or '\\' in name or ':' in name or not name
                    or any(p in {'','.','..'} for p in name.split('/'))
                    or not isinstance(expected,str) or re.fullmatch('[0-9a-f]{64}',expected) is None):
                    raise ValueError('Canonical artifact and full SHA256 required')
                path=self.root/name
                self._no_links(path)
                self.source_stats[name]=self._stat(path)
                if path.name=='weights.pt' and self.bounded_experts and Path(name).parts[0]!='crop-identification':
                    if not 0<path.stat().st_size<=512*1024*1024:raise ValueError('Expert artifact exceeds bound')
                    with path.open('rb') as stream:
                        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:raise ValueError('Expert content pin mismatch')
                elif path.name=='weights.pt':
                    with path.open('rb') as stream:
                        self.sealed[name]=SealedArtifact(stream,expected,max_bytes=512*1024*1024,enabled=True)
                else:
                    if not 0<path.stat().st_size<=1024*1024:raise ValueError('Metadata artifact exceeds bound')
                    content=path.read_bytes()
                    if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Artifact pin mismatch')
                    self.contents[name]=content
                if self._stat(path)!=self.source_stats[name]:raise ValueError('Source changed during preparation')
                self.lease.stats['full_hashes']+=1
            self._check_namespace()
            self.watch.check()
            self.identity=hashlib.sha256(json.dumps({'scope':scope,'pins':self.pins},sort_keys=True).encode()).hexdigest()
        except BaseException:
            self._release();raise

    @staticmethod
    def _stat(path):
        info=path.stat()
        return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns

    def check(self,*,namespace=True):
        super().check(namespace=False)
        if namespace:
            self.watch.check()
            self._check_namespace()
            for name,stamp in self.source_stats.items():
                self._no_links(self.root/name)
                if self._stat(self.root/name)!=stamp:raise RuntimeError('Controlled source changed; explicit new publication required')

    def digest(self,path):
        self.check(namespace=False)
        name=Path(path).resolve(strict=True).relative_to(self.root).as_posix()
        if name not in self.pins:raise ValueError('Unpinned artifact')
        self.lease.stats['calls']+=1;self.lease.stats['immutable_proof_reuses']+=1
        return self.pins[name]

    def read_bundle(self,directory,**kwargs):
        self.check(namespace=CURRENT.get() is not self)
        directory=self.bundle_module._directory(directory)
        relative=directory.relative_to(self.root)
        key=relative.as_posix()
        if key not in self.reads:
            prefix=key+'/'
            if prefix+'metadata.json' in self.contents:
                metadata=self.contents[prefix+'metadata.json'];kind='legacy'
            else:
                descriptor=json.loads(self.contents[prefix+'bundle.json'])
                if (type(descriptor.get('schema_version')) is not int or descriptor.get('schema_version')!=2 or descriptor.get('kind')!='ModelBundle'
                    or descriptor.get('artifacts',{}).get('weights',{}).get('file')!='weights.pt'
                    or descriptor['artifacts']['weights']['sha256']!=self.pins[prefix+'weights.pt']):
                    raise ValueError('Invalid pinned descriptor')
                metadata=json.dumps(descriptor['metadata']).encode();kind='v2'
            value=json.loads(metadata)
            if not isinstance(value,dict) or value.get('ood') is not None:
                raise ValueError('This bounded adapter requires native packages without external OOD inputs')
            self.reads[key]=self.bundle_module.BundleRead(directory,metadata,
                (kind,self.identity,self.pins[prefix+'weights.pt']),None)
        return self.reads[key]

    def load_predictor(self,directory,device,**options):
        from ml.agrivision_ml.inference import Predictor
        read=self.read_bundle(directory)
        name=Path(directory).relative_to(self.root).as_posix()+'/weights.pt'
        if name not in self.sealed and self.bounded_experts:
            self.check()
            with (self.root/name).open('rb') as stream:
                artifact=SealedArtifact(stream,self.pins[name],max_bytes=512*1024*1024,enabled=True)
            try:self.check()
            except BaseException:
                artifact.close();raise
            self.sealed[name]=artifact
            self.lease.stats['full_hashes']+=1
        artifact=self.sealed.pop(name)
        return artifact.load_once(lambda stream:Predictor.from_verified_stream(read.metadata_content,stream,device,**options))

    def ensure_expert(self,package,device):
        """One bound catalog, one resident expert; pending weights are never retained."""
        if not self.bounded_experts:raise RuntimeError('Bounded catalog is disabled')
        if package=='crop-identification' or package+'/weights.pt' not in self.pins:
            raise ValueError('Expert is outside the verified catalog')
        with self.lock:
            self.check()
            registry,_=self.components
            if package in registry.cache:return
            # Remove the old predictor before sealing/loading another expert.
            registry.cache.clear()
            read=self.read_bundle(self.root/package)
            predictor=self.load_predictor(self.root/package,device)
            self.check()
            registry.cache[package]=(read.identity,predictor)

    def _release(self):
        if self.closed:return
        for value in self.sealed.values():value.close()
        if self.watch is not None:self.watch.close()
        self.sealed.clear();self.contents.clear();self.reads.clear()
        if getattr(self,'components',None) is not None:
            registry,crop=self.components
            registry.cache.clear();crop._cache=None
            getattr(crop,'clear_observations',lambda:None)()
            self.components=None
        self.closed=True
