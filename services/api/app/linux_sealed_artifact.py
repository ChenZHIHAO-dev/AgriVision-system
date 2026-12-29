"""Default-off Linux loading primitive; this grants no model or runtime authority.

A bounded, fully hashed stream is sealed by the kernel before a synchronous
restricted loader sees it. The temporary sealed artifact is released after that
single load. Publication/revocation/commit ordering must be supplied separately;
this primitive alone must never enable cross-request reuse.
"""
import hashlib
import io
import os
import re
import sys
from threading import RLock


class UnsupportedImmutableLoad(RuntimeError):
    pass


class SealedArtifact:
    def __init__(self, stream, expected_sha256, *, max_bytes, enabled=False):
        if not isinstance(expected_sha256, str) or re.fullmatch('[0-9a-f]{64}',expected_sha256) is None:
            raise ValueError('Complete content SHA256 required')
        if type(max_bytes) is not int or not 0 < max_bytes <= 2**31:
            raise ValueError('Explicit bounded artifact size required')
        if enabled is not True:
            raise UnsupportedImmutableLoad('Disabled; retain complete-verification path')
        if sys.platform!='linux' or not hasattr(os,'memfd_create'):
            raise UnsupportedImmutableLoad('Kernel sealing unavailable; retain complete verification')
        import fcntl
        names=('F_SEAL_WRITE','F_SEAL_GROW','F_SEAL_SHRINK','F_SEAL_SEAL','F_ADD_SEALS','F_GET_SEALS')
        if not all(hasattr(fcntl,name) for name in names):
            raise UnsupportedImmutableLoad('Required kernel seals unavailable')
        self._fcntl=fcntl
        self._required=fcntl.F_SEAL_WRITE|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_SEAL
        self._fd=None
        self._lock=RLock()
        self._consumed=False
        self.size=0
        try:
            self._fd=os.memfd_create('verified-artifact',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
            digest=hashlib.sha256()
            while True:
                block=stream.read(min(1024*1024,max_bytes-self.size+1))
                if not block:break
                if type(block) is not bytes:raise TypeError('Binary input stream required')
                self.size+=len(block)
                if self.size>max_bytes:raise ValueError('Artifact exceeds explicit loading budget')
                digest.update(block)
                view=memoryview(block)
                while view:
                    written=os.write(self._fd,view)
                    if written<=0:raise OSError('Incomplete sealed artifact write')
                    view=view[written:]
            self.sha256=digest.hexdigest()
            if self.sha256!=expected_sha256:raise ValueError('Artifact content pin mismatch')
            fcntl.fcntl(self._fd,fcntl.F_ADD_SEALS,self._required)
            self.check()
            os.lseek(self._fd,0,os.SEEK_SET)
        except BaseException:
            self.close()
            raise

    def check(self):
        with self._lock:
            if self._fd is None:raise RuntimeError('Sealed artifact released')
            seals=self._fcntl.fcntl(self._fd,self._fcntl.F_GET_SEALS)
            if seals & self._required != self._required:
                raise UnsupportedImmutableLoad('Kernel immutability no longer provable')

    def load_once(self, loader):
        """Loader must fully construct its result synchronously, e.g. weights_only.

        No file handle, callback that defers reads, or unvalidated model may be
        published. Exceptions release the temporary artifact and never restore an
        old predictor. This API does not perform or authorize publication.
        """
        with self._lock:
            self.check()
            if self._consumed:raise RuntimeError('Artifact already consumed')
            self._consumed=True
            try:
                with os.fdopen(os.dup(self._fd),'rb') as verified:
                    value=loader(verified)
                if isinstance(value,io.IOBase):raise ValueError('Deferred file use forbidden')
                self.check()
                return value
            finally:
                self.close()

    def close(self):
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd=None
