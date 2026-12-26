"""Real OS guards on disposable files, never on live packages."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import hashlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE=Path(__file__).resolve().parents[2]/"services/api/app/owner_trial_integrity_lease.py"
spec=importlib.util.spec_from_file_location("integrity_lease_candidate",MODULE)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def case(tmp_path):
    folder=tmp_path/"bundle";folder.mkdir()
    path=folder/"weights.bin";path.write_bytes(b"original")
    calls=[]
    def digest(file):
        calls.append(str(file))
        return hashlib.sha256(Path(file).read_bytes()).hexdigest()
    namespace=SimpleNamespace(_file_sha=digest)
    module.install(namespace)
    return tmp_path,path,calls,namespace


def test_no_lease_never_uses_proof_cache(case):
    root,path,calls,namespace=case
    assert namespace._file_sha(path)==namespace._file_sha(path)
    assert len(calls)==2


@pytest.mark.skipif(os.name!="nt",reason="Mandatory Windows deny-write sharing semantics")
def test_only_immutable_in_request_proof_is_reused(case):
    root,path,calls,namespace=case
    with module.IntegrityLease(root) as lease:
        expected=namespace._file_sha(path)
        assert namespace._file_sha(path)==expected
        assert calls==[str(path)]
        assert lease.stats=={"calls":2,"full_hashes":1,"immutable_proof_reuses":1}
        replacement=path.with_name("replacement.bin");replacement.write_bytes(b"new")
        for operation in (lambda:path.write_bytes(b"bad"),lambda:os.replace(replacement,path),lambda:path.parent.rename(root/"renamed")):
            with pytest.raises(OSError):operation()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    path.write_bytes(b"modified")
    with module.IntegrityLease(root):assert namespace._file_sha(path)!=expected
    assert len(calls)==2


@pytest.mark.skipif(os.name!="nt",reason="Windows file identity and sharing")
def test_same_length_and_restored_mtime_next_request_still_rehashes(case):
    root,path,calls,namespace=case
    old=path.stat()
    with module.IntegrityLease(root):first=namespace._file_sha(path)
    path.write_bytes(b"MODIFIED")
    assert len(b"MODIFIED")==len(b"original")
    os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns))
    with module.IntegrityLease(root):assert namespace._file_sha(path)!=first
    assert len(calls)==2


@pytest.mark.skipif(os.name!="nt",reason="Existing writer must prevent immutable lease")
def test_existing_writer_fails_closed(case):
    root,path,calls,namespace=case
    with path.open("r+b"):
        with module.IntegrityLease(root):
            with pytest.raises(OSError):namespace._file_sha(path)
    assert calls==[]


def test_exception_releases_all_handles(case):
    root,path,calls,namespace=case
    with pytest.raises(RuntimeError):
        with module.IntegrityLease(root):
            namespace._file_sha(path)
            raise RuntimeError("cancelled request")
    path.write_bytes(b"cleanup succeeds")


@pytest.mark.skipif(os.name!="nt",reason="Concurrent consumers share actual immutable handle")
def test_copied_thread_context_does_not_double_hash(case):
    root,path,calls,namespace=case
    with module.IntegrityLease(root):
        contexts=[copy_context(),copy_context()]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(lambda context:context.run(namespace._file_sha,path),contexts))
        assert results[0]==results[1] and len(calls)==1
