"""Windows request-local proof reuse only while OS handles forbid byte changes."""
from contextvars import ContextVar
import ctypes
from ctypes import wintypes
import functools
import os
from pathlib import Path
from threading import RLock

_CURRENT=ContextVar("owner_trial_integrity_lease",default=None)


class FileInfo(ctypes.Structure):
    _fields_=[("attributes",wintypes.DWORD),("creation",wintypes.FILETIME),("access",wintypes.FILETIME),
              ("write",wintypes.FILETIME),("volume",wintypes.DWORD),("size_high",wintypes.DWORD),
              ("size_low",wintypes.DWORD),("links",wintypes.DWORD),("index_high",wintypes.DWORD),("index_low",wintypes.DWORD)]


class IntegrityLease:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.files={};self.directories={};self.lock=RLock()
        self.stats={"calls":0,"full_hashes":0,"immutable_proof_reuses":0}
        self.token=None
        self.kernel=None
        if os.name=="nt":
            self.kernel=ctypes.WinDLL("kernel32",use_last_error=True)
            self.kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
            self.kernel.CreateFileW.restype=wintypes.HANDLE
            self.kernel.GetFileInformationByHandle.argtypes=[wintypes.HANDLE,ctypes.POINTER(FileInfo)]
            self.kernel.GetFileInformationByHandle.restype=wintypes.BOOL
            self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]

    def _open(self,path,*,directory=False):
        # File handles deny write AND delete. Ancestor directory handles deny
        # delete/rename, while permitting unrelated child-file writes.
        access=0x80 if directory else 0x80000000
        sharing=3 if directory else 1
        flags=0x02000000 if directory else 0x80
        handle=self.kernel.CreateFileW(str(path),access,sharing,None,3,flags,None)
        if handle==ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def _identity(self,handle):
        info=FileInfo()
        if not self.kernel.GetFileInformationByHandle(handle,ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (info.volume,info.index_high,info.index_low,info.size_high,info.size_low,
                info.write.dwHighDateTime,info.write.dwLowDateTime)

    def _hold_ancestors(self,path):
        current=path.parent
        while current.is_relative_to(self.root):
            key=os.path.normcase(str(current))
            if key not in self.directories:
                self.directories[key]=self._open(current,directory=True)
            if current==self.root:
                break
            current=current.parent

    def digest(self,path,original):
        path=Path(path).resolve()
        self.stats["calls"]+=1
        if self.kernel is None or not path.is_relative_to(self.root):
            self.stats["full_hashes"]+=1
            return original(path)
        with self.lock:
            self._hold_ancestors(path)
            key=os.path.normcase(str(path))
            handle=self._open(path)
            try:
                identity=self._identity(handle)
                saved=self.files.get(key)
                if saved is not None:
                    if identity!=saved["identity"]:
                        raise OSError("Protected artifact path/identity changed inside request")
                    self.stats["immutable_proof_reuses"]+=1
                    return saved["sha256"]
                # Keep the OS lock throughout the actual original SHA256 read,
                # every later validator consumer, and the request's return.
                value=original(path)
                self.stats["full_hashes"]+=1
                self.files[key]={"handle":handle,"identity":identity,"sha256":value}
                handle=None
                return value
            finally:
                if handle is not None:
                    self.kernel.CloseHandle(handle)

    def __enter__(self):
        self.token=_CURRENT.set(self)
        return self

    def __exit__(self,*_):
        try:
            for entry in self.files.values():
                self.kernel.CloseHandle(entry["handle"])
            for handle in reversed(list(self.directories.values())):
                self.kernel.CloseHandle(handle)
        finally:
            self.files.clear();self.directories.clear()
            _CURRENT.reset(self.token)


def install(module):
    original=module._file_sha
    @functools.wraps(original)
    def checked(path):
        lease=_CURRENT.get()
        return original(path) if lease is None else lease.digest(path,original)
    module._file_sha=checked
    return original
