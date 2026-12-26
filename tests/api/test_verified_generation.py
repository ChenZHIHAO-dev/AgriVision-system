"""Disposable bytes only; actual Windows locks and main ModelBundle interfaces."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from threading import Event

import pytest

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / 'services/api/app'))
import verified_generation as generation

spec = importlib.util.spec_from_file_location('generation_test_model_bundle', BASE / 'ml/agrivision_ml/model_bundle.py')
bundle = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bundle
spec.loader.exec_module(bundle)

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows immutable handles required')


def package(root, version='one', content=b'weights!', v2=False):
    directory = root / version
    directory.mkdir()
    (directory / 'weights.pt').write_bytes(content)
    metadata = {'version': version, 'labels': ['a', 'b'], 'resize': 'letterbox', 'threshold': .9}
    if v2:
        (directory / 'bundle.json').write_text(json.dumps(bundle.ModelBundle(metadata, hashlib.sha256(content).hexdigest()).to_dict()))
    else:
        (directory / 'metadata.json').write_text(json.dumps(metadata))
    pins = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    return directory, pins


@pytest.fixture
def resources():
    items = []
    yield items
    for item in items:
        item.revoke()


def make(root, pins, resources):
    value = generation.Generation(root, pins, scope='local-test', bundle_module=bundle)
    resources.append(value)
    return value


def test_cold_once_hot_zero_and_exact_immutable_handoff(tmp_path, resources):
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    cold = value.lease.stats['full_hashes']
    for _ in range(3):
        with value.context():
            read = value.read_bundle(directory)
            assert type(read.weights_content) is bytes
            assert read.weights_content == b'weights!'
            assert value.digest(directory / 'weights.pt') == pins['one/weights.pt']
    assert cold == 2 and value.lease.stats['full_hashes'] == cold
    assert value.lease.stats['immutable_proof_reuses'] == 3


def test_same_size_same_mtime_replacement_blocked_then_new_generation(tmp_path, resources):
    directory, pins = package(tmp_path)
    old_stat = (directory / 'weights.pt').stat()
    old = make(tmp_path, pins, resources)
    with pytest.raises(OSError):
        (directory / 'weights.pt').write_bytes(b'CHANGED!')
    old.revoke()
    (directory / 'weights.pt').write_bytes(b'CHANGED!')
    os.utime(directory / 'weights.pt', ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    with pytest.raises(ValueError, match='pin mismatch'):
        generation.Generation(tmp_path, pins, scope='local-test', bundle_module=bundle)
    pins['one/weights.pt'] = hashlib.sha256(b'CHANGED!').hexdigest()
    new = make(tmp_path, pins, resources)
    assert new.identity != old.identity
    assert new.read_bundle(directory).weights_content == b'CHANGED!'


def test_format_addition_fails_closed(tmp_path, resources):
    directory, pins = package(tmp_path, v2=True)
    value = make(tmp_path, pins, resources)
    value.read_bundle(directory)
    (directory / 'metadata.json').write_text('{}')
    with pytest.raises(ValueError, match='membership/format'):
        value.read_bundle(directory)


def test_bad_descriptor_does_not_silently_reuse_old(tmp_path, resources):
    first, first_pins = package(tmp_path)
    old = make(tmp_path, first_pins, resources)
    manager = generation.GenerationManager('local-test')
    manager.activate(old, lambda value: value.read_bundle(first))
    directory, pins = package(tmp_path, 'bad', v2=True)
    descriptor = json.loads((directory / 'bundle.json').read_text())
    descriptor['artifacts']['weights']['sha256'] = '0' * 64
    (directory / 'bundle.json').write_text(json.dumps(descriptor))
    pins['bad/bundle.json'] = hashlib.sha256((directory / 'bundle.json').read_bytes()).hexdigest()
    bad = make(tmp_path, pins, resources)
    with pytest.raises(ValueError, match='Descriptor weights'):
        manager.activate(bad, lambda value: value.read_bundle(directory))
    with pytest.raises(RuntimeError, match='No active'):
        with manager.use():
            pass
    manager.rollback(old, lambda value: value.read_bundle(first))
    with manager.use() as current:
        assert current is old and current.read_bundle(first).metadata['version'] == 'one'


def test_revoke_during_inference_discards_result_and_releases(tmp_path, resources):
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    manager = generation.GenerationManager('local-test')
    manager.activate(value, lambda item: item.read_bundle(directory))
    started, finish = Event(), Event()
    def inference():
        with manager.use():
            started.set()
            assert finish.wait(5)
            return 'must not escape'
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(inference)
        assert started.wait(5)
        manager.revoke(value)
        assert value.revoked.is_set() and not value.closed
        finish.set()
        with pytest.raises(RuntimeError, match='revoked'):
            task.result(timeout=5)
    assert value.closed
    with pytest.raises(RuntimeError):
        manager.rollback(value, lambda _: None)
    (directory / 'weights.pt').write_bytes(b'released')


def test_concurrent_readers_share_one_generation(tmp_path, resources):
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    manager = generation.GenerationManager('local-test')
    manager.activate(value, lambda item: item.read_bundle(directory))
    def read(_):
        with manager.use() as current:
            return current.read_bundle(directory).identity
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(set(pool.map(read, range(20)))) == 1
    assert value.lease.stats['full_hashes'] == 2


def test_scope_change_fails_closed(tmp_path, resources):
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    manager = generation.GenerationManager('other-scope')
    with pytest.raises(ValueError, match='scope mismatch'):
        manager.activate(value, lambda _: None)
    assert manager.active is None


def test_exception_restores_context_without_reusing_unpinned_content(tmp_path, resources):
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    with pytest.raises(ValueError):
        with value.context():
            assert generation.CURRENT.get() is value
            raise ValueError('cancelled')
    assert generation.CURRENT.get() is None and value.users == 0
    with pytest.raises((ValueError, OSError)):
        value.digest(tmp_path / 'absent')


def test_existing_writer_prevents_activation(tmp_path):
    directory, pins = package(tmp_path)
    with (directory / 'weights.pt').open('r+b'):
        with pytest.raises(OSError):
            generation.Generation(tmp_path, pins, scope='local-test', bundle_module=bundle)


def test_unsupported_platform_never_enables_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(generation.os, 'name', 'posix')
    with pytest.raises(RuntimeError, match='full verification'):
        generation.Generation(tmp_path, {'x': '0' * 64}, scope='test', bundle_module=bundle)


def test_ood_artifact_verification_uses_same_pinned_content_only_in_context(tmp_path, resources, monkeypatch):
    from types import SimpleNamespace
    directory, pins = package(tmp_path)
    value = make(tmp_path, pins, resources)
    namespace = SimpleNamespace(_file_sha=bundle.artifact_sha256)
    original_read, original_digest = bundle.read_bundle, bundle.artifact_sha256
    calls = []
    actual = hashlib.file_digest
    def counted(*args, **kwargs):
        calls.append(1)
        return actual(*args, **kwargs)
    monkeypatch.setattr(hashlib, 'file_digest', counted)
    try:
        generation.install(bundle, namespace)
        with value.context():
            assert bundle.artifact_sha256(directory / 'weights.pt') == pins['one/weights.pt']
            assert namespace._file_sha(directory / 'weights.pt') == pins['one/weights.pt']
        assert calls == []
        assert bundle.artifact_sha256(directory / 'weights.pt') == pins['one/weights.pt']
        assert len(calls) == 1
    finally:
        bundle.read_bundle, bundle.artifact_sha256 = original_read, original_digest


def test_new_permitted_generation_switch_keeps_requests_whole(tmp_path, resources):
    first, pins1 = package(tmp_path)
    second, pins2 = package(tmp_path, 'two', b'newbytes', v2=True)
    one, two = make(tmp_path, pins1, resources), make(tmp_path, pins2, resources)
    manager = generation.GenerationManager('local-test')
    manager.activate(one, lambda current: current.read_bundle(first))
    with manager.use() as selected:
        manager.activate(two, lambda current: current.read_bundle(second))
        assert selected.read_bundle(first).metadata['version'] == 'one'
    with manager.use() as selected:
        assert selected.read_bundle(second).metadata['version'] == 'two'
    manager.rollback(one, lambda current: current.read_bundle(first))
    with manager.use() as selected:
        assert selected is one


def test_existing_writable_mapping_also_prevents_path_lease(tmp_path):
    import mmap
    directory,pins=package(tmp_path)
    stream=(directory/'weights.pt').open('r+b')
    mapped=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_WRITE)
    stream.close()
    try:
        with pytest.raises(OSError):
            generation.Generation(tmp_path,pins,scope='local-test',bundle_module=bundle)
    finally:
        mapped.close()


def test_commit_requires_exit_and_revoke_wins_before_commit(tmp_path, resources):
    directory,pins=package(tmp_path)
    value=make(tmp_path,pins,resources)
    manager=generation.GenerationManager('local-test')
    manager.activate(value,lambda current:current.read_bundle(directory))
    saved=[]
    with manager.use():
        with pytest.raises(RuntimeError,match='Exit manager.use'):
            manager.commit(value,lambda:saved.append('invalid'))
    manager.commit(value,lambda:saved.append('before-revoke'))
    manager.revoke(value)
    with pytest.raises(RuntimeError,match='inactive'):
        manager.commit(value,lambda:saved.append('after-revoke'))
    assert saved==['before-revoke']


def test_commit_and_revoke_are_atomically_ordered(tmp_path, resources):
    directory,pins=package(tmp_path)
    value=make(tmp_path,pins,resources)
    manager=generation.GenerationManager('local-test')
    manager.activate(value,lambda current:current.read_bundle(directory))
    entered,finish,revoked=Event(),Event(),Event()
    log=[]
    def commit():
        def persist():
            entered.set()
            assert finish.wait(5)
            log.append('commit')
        manager.commit(value,persist)
    def revoke():
        value.revoke()
        log.append('revoke')
        revoked.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(commit)
        assert entered.wait(5)
        second=pool.submit(revoke)
        assert not revoked.wait(.05)
        finish.set()
        first.result(timeout=5);second.result(timeout=5)
    assert log==['commit','revoke']
