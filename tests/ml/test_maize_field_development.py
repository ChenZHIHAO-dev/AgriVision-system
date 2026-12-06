"""CPU synthetic only; never instantiate ConvNeXt or decode images."""
import copy
import pytest
import torch
from torch import nn
from scripts.maize_field_development import join_and_weights, approved
from scripts.radish_development import configure_stage, optimizer_for, accumulated_step


def cohort():
    rows=[]; sources=[]
    for label in ('a','b','c','d'):
        for role,count in [('baseline',3),('field',2)]:
            for index in range(count):
                r=dict(path=f'{label}/{role}/{index}',label=label,group=f'{role}-{index%2}',split='train',sha256=f'{label}-{role}-{index}')
                rows.append(r); sources.append(dict(r,role=role))
    return rows,sources


def test_probabilities_and_indices():
    rows,sources=cohort(); joined,train,w=join_and_weights(rows,sources,list('abcd'))
    assert sum(w)==pytest.approx(1)
    for label in 'abcd':
        for role in ('baseline','field'):
            assert sum(x for r,x in zip(train,w) if r['label']==label and r['role']==role)==pytest.approx(.125)
    a=torch.multinomial(torch.tensor(w),3306,replacement=True,generator=torch.Generator().manual_seed(42))
    b=torch.multinomial(torch.tensor(w),3306,replacement=True,generator=torch.Generator().manual_seed(42))
    assert torch.equal(a,b) and a.min()>=0 and a.max()<len(train)


def test_join_refuses_missing_duplicate_and_wrong_role():
    rows,sources=cohort()
    for bad in (sources[:-1],sources+[sources[0]],[dict(r,role='source_role') for r in sources]):
        with pytest.raises(ValueError): join_and_weights(rows,bad,list('abcd'))


def test_external_review_failclosed():
    with pytest.raises(ValueError): approved({}, {'x':'sha'})
    with pytest.raises(ValueError): approved({'decision':'APPROVE_EXACT_EXECUTION','closure':{}}, {'x':'sha'})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.features=nn.Sequential(*[nn.Linear(3,3) for _ in range(8)]); self.classifier=nn.Linear(3,4)
    def forward(self,x): return self.classifier(self.features(x))


def test_partial_helpers_accumulation_short_window():
    torch.manual_seed(42); model=Tiny(); same=copy.deepcopy(model)
    configure_stage(model,True)
    assert not model.features[0].training and not model.features[7].training and model.classifier.training
    configure_stage(model,False)
    assert model.features[7].training and not model.features[0].training
    frozen={n:p.clone() for n,p in model.named_parameters() if not p.requires_grad}
    configure_stage(same,False); opt=optimizer_for(model); reference=optimizer_for(same)
    batches=[(torch.randn(2,3),torch.tensor([0,1])),(torch.randn(1,3),torch.tensor([3]))]
    loss,count,steps=accumulated_step(model,opt,batches)
    reference.zero_grad(); nn.functional.cross_entropy(same(torch.cat([x for x,y in batches])),torch.cat([y for x,y in batches])).backward(); reference.step()
    assert count==3 and steps==1
    assert all(torch.allclose(a,b,atol=1e-7) for a,b in zip(model.parameters(),same.parameters()))
    assert all(torch.equal(dict(model.named_parameters())[n],p) for n,p in frozen.items())


def test_pid_parse_and_update_provenance():
    from scripts.maize_field_development import other_cuda_pids, update_record
    assert other_cuda_pids('123\n456\n123',123)==[456]
    assert other_cuda_pids('123',123)==[]
    with pytest.raises(ValueError): other_cuda_pids('N/A',123)
    indices=[9,2,9,7,1]
    first=update_record(1,indices,0,4,True); last=update_record(2,indices,4,1,False)
    assert first['indices']==[9,2,9,7] and first['optimizer_success']
    assert last['indices']==[1] and last['optimizer_skipped'] and last['draw_end_exclusive']==5
    with pytest.raises(ValueError): update_record(3,indices,5,1,True)


def test_owned_descendant_cleanup(tmp_path):
    import json,os,subprocess,sys,time
    from scripts.maize_field_development import cleanup_owned_tree, start_owned
    if os.name!='nt': pytest.skip('Windows owned JobObject fixture')
    pidfile=tmp_path/'descendant.txt'
    code="import subprocess,sys,time,pathlib; sys.stdin.readline(); p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(120)"
    root=start_owned([sys.executable,'-c',code,str(pidfile)])
    try:
        deadline=time.monotonic()+10
        while not pidfile.exists() and time.monotonic()<deadline: time.sleep(.05)
        child=int(pidfile.read_text())
        import ctypes
        from ctypes import wintypes as w
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD]; kernel.OpenProcess.restype=w.HANDLE
        kernel.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD]; kernel.WaitForSingleObject.restype=w.DWORD
        kernel.CloseHandle.argtypes=[w.HANDLE]
        handle=kernel.OpenProcess(0x100000,False,child)
        assert handle
        try:
            cleanup_owned_tree(root)
            assert kernel.WaitForSingleObject(handle,5000)==0
        finally: kernel.CloseHandle(handle)
        assert root.poll() is not None
    finally:
        if root.poll() is None: cleanup_owned_tree(root)


@pytest.mark.parametrize('failure',['early setup failure','Memory gate exceeded','Synthetic gate too slow','Measured projection exceeds remaining budget'])
def test_gate_rejection_keeps_partial_evidence(tmp_path,failure):
    import json
    from scripts.maize_field_development import GateEvidence
    path=tmp_path/'synthetic-gate.json'
    memory={'peak_allocated_bytes':123,'peak_reserved_bytes':456,'whole_gpu_free_bytes':789}
    with pytest.raises(RuntimeError,match=failure):
        with GateEvidence(path,lambda:memory,clock=lambda:10.) as evidence:
            if failure!='early setup failure':
                evidence.data['single_micro_update_seconds'].append(.1)
                evidence.data['fp32_val_batch_seconds'].append(.2)
                evidence.data['projection_seconds']=9999
                evidence.checkpoint()
            raise RuntimeError(failure)
    value=json.loads(path.read_text())
    assert value['status']=='rejected' and failure in value['reason']
    assert value['memory']==memory and value['elapsed_seconds']==0
    assert value['projection_seconds']==(None if failure=='early setup failure' else 9999)
    assert len(value['single_micro_update_seconds'])==(0 if failure=='early setup failure' else 1)


def test_gate_partial_receipt_and_memory_query_failure(tmp_path):
    import json
    from scripts.maize_field_development import GateEvidence
    def unavailable(): raise RuntimeError('mock CUDA unavailable')
    path=tmp_path/'synthetic-gate.json'
    with pytest.raises(ValueError):
        with GateEvidence(path,unavailable) as evidence:
            evidence.data['single_micro_update_seconds'].append(.125)
            evidence.checkpoint()
            assert json.loads(path.read_text())['status']=='running'
            raise ValueError('mock early failure')
    value=json.loads(path.read_text())
    assert value['single_micro_update_seconds']==[.125]
    assert 'mock CUDA unavailable' in value['memory_snapshot_error']
    assert 'mock early failure' in value['reason']


def test_exact_resident_exception():
    from scripts.maize_field_development import validate_resident
    resident={'pid':37364,'name':'HipsDaemon'}
    good={'pid':37364,'name':'HipsDaemon','creation_time_status':'protected_unavailable','creation_time_utc':None}
    assert validate_resident([37364],resident,lambda pid:good)['creation_time_status']=='protected_unavailable'
    readable=dict(good,creation_time_status='readable',creation_time_utc='2026-12-06T00:00:00Z')
    assert validate_resident([37364],resident,lambda pid:readable)['creation_time_utc']
    for other in ([1],[37364,1]):
        with pytest.raises(RuntimeError): validate_resident(other,resident,lambda pid:good)
    for bad in (dict(good,pid=1),dict(good,name='hipsdaemon'),dict(good,name='python'),dict(good,creation_time_status='readable')):
        with pytest.raises(RuntimeError): validate_resident([37364],resident,lambda pid:bad)
    def failed(pid): raise RuntimeError('protected query failed')
    with pytest.raises(RuntimeError,match='protected query failed'): validate_resident([37364],resident,failed)
    with pytest.raises(ValueError): validate_resident([37364],dict(resident,pid=1),lambda pid:good)


def test_guarded_tail_two_example_mean_and_numeric_observer():
    torch.manual_seed(43); model=Tiny(); configure_stage(model,False); same=copy.deepcopy(model)
    opt=optimizer_for(model); reference=optimizer_for(same); events=[]
    x=torch.randn(2,3); y=torch.tensor([1,3])
    loss,count,success=accumulated_step(model,opt,[(x,y)],observer=events.append,finite_guard=True)
    reference.zero_grad(); target=nn.functional.cross_entropy(same(x),y); target.backward(); reference.step()
    assert count==2 and success==1 and loss/2==pytest.approx(float(target.detach()))
    assert all(torch.allclose(a,b,atol=1e-7) for a,b in zip(model.parameters(),same.parameters()))
    assert [e['event'] for e in events]==['before_optimizer_step','finished']
    assert events[0]['gradient_finite'] and events[0]['gradient_dtypes']==['torch.float32']
    assert events[-1]['optimizer_success'] and events[-1]['scaler_status']=='not_applicable'
    assert events[-1]['scaler_before'] is None and events[-1]['scaler_after'] is None


@pytest.mark.parametrize('kind',['loss','gradient'])
def test_guard_rejects_nonfinite_before_optimizer_mutation(kind):
    torch.manual_seed(44); model=Tiny(); configure_stage(model,False); optimizer=optimizer_for(model); events=[]
    if kind=='loss': model.classifier.register_forward_hook(lambda module,args,value:value*float('nan'))
    else: model.classifier.weight.register_hook(lambda grad:grad*float('nan'))
    before=[p.detach().clone() for p in model.parameters()]
    with pytest.raises(RuntimeError,match='Nonfinite '+kind):
        accumulated_step(model,optimizer,[(torch.randn(2,3),torch.tensor([0,1]))],observer=events.append,finite_guard=True)
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters())) and not optimizer.state
    assert events[-1]['event']=='finished' and not events[-1]['optimizer_success']
    assert 'Nonfinite '+kind in events[-1]['reason']
