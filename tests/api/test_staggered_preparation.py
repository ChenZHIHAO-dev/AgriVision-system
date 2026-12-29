"""Deterministic ordering and fault injection, not genuine Linux/RAM evidence."""
import hashlib,importlib.util,json,os
from pathlib import Path
from types import SimpleNamespace
import pytest
from app import linux_verified_generation as linux

root=Path(os.environ.get('AGRIVISION_TEST_BASE',Path(__file__).resolve().parents[2]))
spec=importlib.util.spec_from_file_location('_stagger_catalog',Path(__file__).with_name('test_bounded_catalog.py'))
catalog_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(catalog_module)
catalog=catalog_module.catalog
admin_hash=catalog_module.admin_hash

@pytest.fixture
def staged(tmp_path,monkeypatch):
    folder=tmp_path/'models';events=[];seals=[];hooks={}
    for name in ('crop-identification','cucumber','tomato','maize','peanut','wheat'):
        catalog_module.old.package(folder,name)
    pins=catalog_module.old.pins(folder)
    monkeypatch.setattr(linux,'sys',SimpleNamespace(platform='linux'))
    class Watch:
        def __init__(self,paths):pass
        def check(self):events.append(('source_check',None))
        def close(self):events.append(('watch_close',None))
    class Seal:
        def __init__(self,stream,expected,**kwargs):
            self.closed=False;self.name=Path(stream.name).parent.name
            events.append(('seal',self.name))
            data=stream.read()
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Synthetic content pin mismatch')
            seals.append(self)
            if hooks.get('seal'):hooks['seal'](self)
        def load_once(self,callback):
            try:
                events.append(('native_load',self.name))
                if hooks.get('load'):hooks['load'](self)
                return callback(None)
            finally:self.close()
        def close(self):self.closed=True;events.append(('release',self.name))
    digest=hashlib.file_digest
    def full_hash(stream,*args,**kwargs):
        events.append(('hash_begin',Path(stream.name).parent.name))
        assert not any(not seal.closed for seal in seals),'A seal overlaps the catalog streaming phase'
        value=digest(stream,*args,**kwargs)
        events.append(('hash_end',Path(stream.name).parent.name))
        return value
    monkeypatch.setattr(linux,'hashlib',SimpleNamespace(file_digest=full_hash,sha256=hashlib.sha256))
    monkeypatch.setattr(linux,'LinuxSourceWatch',Watch);monkeypatch.setattr(linux,'SealedArtifact',Seal)
    from ml.agrivision_ml import inference
    monkeypatch.setattr(inference,'Predictor',SimpleNamespace(from_verified_stream=lambda content,*a,**k:json.loads(content)))
    return SimpleNamespace(root=folder,pins=pins,events=events,seals=seals,hooks=hooks)

def generation(s,bounded=True,pins=None):
    from ml.agrivision_ml import model_bundle
    return linux.LinuxGeneration(s.root,pins or s.pins,scope='synthetic-admin',bundle_module=model_bundle,bounded_experts=bounded)

def test_stagger_order_complete_catalog_has_no_seal_until_late_m2_load(staged):
    s=staged;g=generation(s)
    try:
        assert g.sealed=={} and not s.seals
        assert {name for event,name in s.events if event=='hash_end'}=={p.split('/')[0] for p in s.pins}
        hash_end=max(i for i,row in enumerate(s.events) if row[0]=='hash_end')
        with g.context():g.load_predictor(s.root/'crop-identification','cpu')
        assert min(i for i,row in enumerate(s.events) if row[0]=='seal')>hash_end
        assert all(value.closed for value in s.seals) and not g.sealed
    finally:g.revoke()

def test_stagger_default_single_expert_keeps_original_eager_semantics(staged):
    s=staged;pins={k:v for k,v in s.pins.items() if k.split('/')[0] in {'crop-identification','cucumber'}}
    g=generation(s,False,pins)
    assert len(g.sealed)==2 and len(s.seals)==2
    g.revoke();assert all(value.closed for value in s.seals)

def test_stagger_m2_tamper_between_scan_and_load_is_rehashed_even_without_stat_alarm(staged,monkeypatch):
    s=staged;g=generation(s);file=s.root/'crop-identification/weights.pt'
    data=file.read_bytes();file.write_bytes(bytes([data[0]^1])+data[1:])
    monkeypatch.setattr(g,'_stat',lambda path:g.source_stats[path.relative_to(g.root).as_posix()])
    try:
        with pytest.raises(ValueError,match='pin mismatch'):
            with g.context():g.load_predictor(file.parent,'cpu')
        assert not any(event=='native_load' for event,_ in s.events)
        assert not g.sealed and not s.seals
    finally:g.revoke()

def test_stagger_revocation_between_scan_and_seal_refuses_load(staged):
    s=staged;g=generation(s);g.revoke()
    with pytest.raises(RuntimeError,match='revoked|released'):
        g.load_predictor(s.root/'crop-identification','cpu')
    assert not s.seals

def test_stagger_revocation_during_late_seal_closes_new_artifact(staged):
    s=staged;g=generation(s);s.hooks['seal']=lambda _:g.revoke()
    with pytest.raises(RuntimeError,match='revoked|released'):
        with g.context():g.load_predictor(s.root/'crop-identification','cpu')
    assert s.seals and all(value.closed for value in s.seals)
    assert not any(event=='native_load' for event,_ in s.events)
    assert g.closed and not g.sealed

def test_stagger_native_load_failure_releases_late_m2_seal(staged):
    s=staged;g=generation(s)
    def fail(_):raise RuntimeError('Synthetic native load failure')
    s.hooks['load']=fail
    try:
        with pytest.raises(RuntimeError,match='native load failure'):
            with g.context():g.load_predictor(s.root/'crop-identification','cpu')
        assert s.seals and all(value.closed for value in s.seals) and not g.sealed
    finally:g.revoke()

def test_stagger_metadata_pin_failure_cannot_create_any_seal(staged):
    s=staged;pins=dict(s.pins);pins['wheat/metadata.json']='0'*64
    with pytest.raises(ValueError,match='pin mismatch'):generation(s,pins=pins)
    assert not s.seals

def test_stagger_late_expert_admission_failure_precedes_m2_load(tmp_path,monkeypatch,admin_hash,request):
    from app.models import ModelRegistry
    original=ModelRegistry.metadata;loads=[]
    monkeypatch.setattr(ModelRegistry,'metadata',lambda self,crop:None if crop=='wheat' else original(self,crop))
    original_load=linux.LinuxGeneration.load_predictor
    def load(self,*args,**kwargs):loads.append(str(args[0]));return original_load(self,*args,**kwargs)
    monkeypatch.setattr(linux.LinuxGeneration,'load_predictor',load)
    stream=catalog_module.catalog.__wrapped__(tmp_path,monkeypatch,admin_hash,request)
    with pytest.raises(ValueError,match='preparation not permitted'):next(stream)
    assert loads==[]

def test_stagger_rollback_streams_all_before_new_m2_seal(catalog,monkeypatch):
    s=catalog;events=[]
    digest=linux.hashlib.file_digest;seal=linux.SealedArtifact
    def full_hash(stream,*args,**kwargs):
        value=digest(stream,*args,**kwargs);events.append(('hash',Path(stream.name).parent.name));return value
    def late_seal(stream,*args,**kwargs):
        events.append(('seal',Path(stream.name).parent.name));return seal(stream,*args,**kwargs)
    monkeypatch.setattr(linux,'hashlib',SimpleNamespace(file_digest=full_hash,sha256=hashlib.sha256))
    monkeypatch.setattr(linux,'SealedArtifact',late_seal)
    fresh=s.runtime.rollback(s.generation)
    assert fresh is not s.generation and s.generation.closed
    assert {name for kind,name in events if kind=='hash'}=={'crop-identification','tomato','cucumber','maize','peanut','wheat'}
    assert min(i for i,row in enumerate(events) if row[0]=='seal')>max(i for i,row in enumerate(events) if row[0]=='hash')
    assert not fresh.sealed and fresh.components[0].cache=={}
