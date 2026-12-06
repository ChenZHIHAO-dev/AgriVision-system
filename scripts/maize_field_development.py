"""One fixed maize field adaptation. Default plan reads metadata only; execute needs exact external review."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/experiments/maize-field-20261206.json'
DEPENDENCIES = ['scripts/maize_field_development.py', 'scripts/radish_development.py',
                'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/sampling.py',
                'ml/agrivision_ml/train.py', 'ml/agrivision_ml/model.py',
                'ml/agrivision_ml/tasks/__init__.py', 'ml/agrivision_ml/preprocessing/images.py',
                'ml/agrivision_ml/__init__.py', 'ml/agrivision_ml/inference.py',
                'ml/agrivision_ml/preprocessing/__init__.py']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def csvrows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def join_and_weights(rows, sources, labels):
    key = lambda r: tuple(r[k] for k in ('path','label','group','split'))
    keyed = {key(r):r for r in sources}
    if len(keyed) != len(sources) or len({key(r) for r in rows}) != len(rows):
        raise ValueError('Duplicate join key')
    if set(keyed) != {key(r) for r in rows}:
        raise ValueError('Source join mismatch')
    joined = [dict(r, role=keyed[key(r)]['role']) for r in rows]
    if any(r['role'] not in ('baseline','field') or r['label'] not in labels or
           r['split'] not in ('train','val') or not r['group'] for r in joined):
        raise ValueError('Unsupported row/role')
    train = [r for r in joined if r['split']=='train']
    groups = defaultdict(set); counts = Counter()
    for r in train:
        groups[r['label'],r['role']].add(r['group'])
        counts[r['label'],r['role'],r['group']] += 1
    if set(groups) != {(label,role) for label in labels for role in ('baseline','field')}:
        raise ValueError('Missing class-role cell')
    weights = [1/(len(labels)*2*len(groups[r['label'],r['role']])*counts[r['label'],r['role'],r['group']]) for r in train]
    return joined, train, weights


def association_audit(config, joined):
    """Transitive metadata identity closure, never final pixels."""
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        if parent[x] != x: parent[x] = find(parent[x])
        return parent[x]
    def union(keys):
        keys=[x for x in keys if x and not x.endswith(':')]
        for x in keys[1:]: parent[find(x)] = find(keys[0])
    prep=ROOT/'data/maize/prepared'
    def pkey(path): return 'p:'+str(Path(path).resolve()).casefold()
    def add(r, base):
        keys=[pkey(base/r['path']), 'h:'+r.get('sha256',''), 'g:'+r.get('group','')]
        union(keys); return keys[0]
    original=csvrows(ROOT/config['inputs']['final_manifest']['path'])
    if sum(r['split']=='test' for r in original)!=564: raise ValueError('Expected original final564')
    finals=[add(r,prep/'images') for r in original if r['split']=='test']
    for r in original: add(r,prep/'images')
    for r in csvrows(ROOT/config['inputs']['pv_sources']['path']):
        union([pkey(prep/'images'/r['path']), pkey(prep/r['source_path']),
               'h:'+r.get('source_sha256',''), 'g:'+r.get('group',''), 'g:'+r.get('source_group','')])
    report=read(ROOT/config['inputs']['manifest_report']['path'])
    # Report lists label-relative prepared paths for reviewed identity components.
    for group in report.get('conflicting_groups',[]): union([pkey(prep/'images'/p) for p in group])
    decisions=Counter()
    for r in csvrows(ROOT/config['inputs']['overlap_review']['path']):
        decisions[r['decision']]+=1
        if r['decision'] in ('same','same_leaf','same_image','confirmed_same_leaf','confirmed_same_capture_burst'):
            union([pkey(ROOT/r['left']),pkey(ROOT/r['right']),'h:'+r['left_sha256'],'h:'+r['right_sha256']])
        elif r['decision'] != 'different': raise ValueError('Unrecognized review decision')
    keys=[add(r,ROOT) for r in joined]; finalroots={find(x) for x in finals}
    hits=[r['path'] for r,k in zip(joined,keys) if find(k) in finalroots]
    splits=defaultdict(set)
    for r,k in zip(joined,keys): splits[find(k)].add(r['split'])
    conflicts=[k for k,v in splits.items() if len(v)>1]
    if hits or conflicts: raise ValueError('Detected final/crosssplit association: '+str((hits[:3],len(conflicts))))
    return {'final_metadata_rows':564,'detected_final_links':0,'detected_crosssplit_components':0,
            'review_decisions':dict(decisions),'limitation':'Available metadata closure only; unknown same-leaf/near-duplicate relations unresolved, not independent field acceptance.'}


def plan(config):
    if config.get('prior_charge_seconds')!=236 or config['resources']['parent_hard_wall_seconds']!=3364: raise ValueError('Lifetime budget changed')
    if config.get('resident_exception')!={'pid':37364,'name':'HipsDaemon'}: raise ValueError('Resident exception changed')
    observation=read(ROOT/config['inputs']['prior_charge_observation']['path'])
    if observation['conservative_elapsed_upper_bound_seconds']!=236: raise ValueError('Prior charge changed')
    for spec in config['inputs'].values():
        if digest(ROOT/spec['path']) != spec['sha256']: raise ValueError('Input identity changed: '+spec['path'])
    labels=list(read(ROOT/config['inputs']['labels']['path'])['labels'])
    if labels != config['labels']: raise ValueError('Label order mismatch')
    joined,train,weights=join_and_weights(csvrows(ROOT/config['inputs']['manifest']['path']),csvrows(ROOT/config['inputs']['sources']['path']),labels)
    if Counter((r['role'],r['split']) for r in joined)!=Counter({('baseline','train'):2587,('field','train'):719,('baseline','val'):553,('field','val'):370}): raise ValueError('Cohort changed')
    for r in joined:
        p=(ROOT/r['path']).resolve()
        if not p.is_relative_to(ROOT) or not p.is_file(): raise ValueError('Missing/uncontained image')
    output=ROOT/config['output']
    if output.exists(): raise FileExistsError('Run name already used')
    with zipfile.ZipFile(ROOT/'artifacts/history.zip') as z:
        if any(config['run_name'] in n for n in z.namelist()): raise FileExistsError('Archived run name')
    audit=association_audit(config,joined)
    role=Counter()
    for r,w in zip(train,weights): role[r['role']]+=w
    closure={spec['path']:spec['sha256'] for spec in config['inputs'].values()}
    closure.update({p:digest(ROOT/p) for p in DEPENDENCIES})
    closure[str(CONFIG.relative_to(ROOT)).replace('\\','/')]=digest(CONFIG)
    return {'closure':closure,'audit':audit,'expected_role_mass':dict(role),'draws':3306,'decode_count':0},joined,train,weights


def approved(record, closure):
    if record.get('decision')!='APPROVE_EXACT_EXECUTION' or record.get('closure')!=closure or record.get('association_closure_accepted') is not True or record.get('initialization_amendment_accepted') is not True:
        raise ValueError('External exact closure/association/init approval absent or stale')


def update_record(attempt, indices, start, count, success):
    selected=indices[start:start+count]
    if len(selected)!=count: raise ValueError('Update draw span exceeds epoch')
    return {'attempt':attempt,'draw_start':start,'draw_end_exclusive':start+count,
            'indices':selected,'optimizer_success':bool(success),'optimizer_skipped':not bool(success)}


def other_cuda_pids(text, own_pid):
    rows=[row.strip() for row in text.splitlines() if row.strip()]
    if any(not row.isdecimal() for row in rows): raise ValueError('Unparseable CUDA process PID')
    return sorted({int(row) for row in rows if int(row)!=own_pid})


def resident_identity(pid):
    # Read exactly one PID and three identity fields; never command line or service control.
    if pid!=37364: raise ValueError('Unapproved resident PID')
    script="$ErrorActionPreference='Stop'; $p=Get-Process -Id 37364 -ErrorAction Stop; $stamp=$null; $status='protected_unavailable'; try { $stamp=$p.StartTime.ToUniversalTime().ToString('o'); $status='readable' } catch {}; [pscustomobject]@{pid=$p.Id;name=$p.ProcessName;creation_time_utc=$stamp;creation_time_status=$status} | ConvertTo-Json -Compress"
    return json.loads(subprocess.check_output(['powershell','-NoProfile','-NonInteractive','-Command',script],text=True))


def validate_resident(others, resident, query=resident_identity):
    if resident!={'pid':37364,'name':'HipsDaemon'}: raise ValueError('Resident exception identity changed')
    if not others: return {'listed':False,'allowed_resident':resident}
    if others!=[37364]: raise RuntimeError('Other CUDA compute process present: '+str(others))
    identity=query(37364)
    if identity.get('pid')!=37364 or identity.get('name')!='HipsDaemon': raise RuntimeError('Exact resident identity mismatch')
    if identity.get('creation_time_status') not in ('readable','protected_unavailable'): raise RuntimeError('Resident creation-time status invalid')
    if identity['creation_time_status']=='readable' and not identity.get('creation_time_utc'): raise RuntimeError('Missing readable resident creation time')
    return dict(identity,listed=True,creation_time_binding='record current readable value; historical protected timestamp unavailable')


def start_owned(command):
    """Windows JobObject owns only this root and descendants; stdin handshake prevents spawn race."""
    if os.name!='nt': raise RuntimeError('Owned execution requires Windows JobObject')
    import ctypes
    from ctypes import wintypes as w
    class Basic(ctypes.Structure):
        _fields_=[('process_time',ctypes.c_longlong),('job_time',ctypes.c_longlong),('flags',w.DWORD),('min_working',ctypes.c_size_t),('max_working',ctypes.c_size_t),('active_limit',w.DWORD),('affinity',ctypes.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class IO(ctypes.Structure):
        _fields_=[(n,ctypes.c_ulonglong) for n in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
    class Extended(ctypes.Structure):
        _fields_=[('basic',Basic),('io',IO),('process_memory',ctypes.c_size_t),('job_memory',ctypes.c_size_t),('peak_process',ctypes.c_size_t),('peak_job',ctypes.c_size_t)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR]; kernel.CreateJobObjectW.restype=w.HANDLE
    kernel.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]; kernel.SetInformationJobObject.restype=w.BOOL
    kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]; kernel.AssignProcessToJobObject.restype=w.BOOL
    kernel.TerminateJobObject.argtypes=[w.HANDLE,w.UINT]; kernel.TerminateJobObject.restype=w.BOOL
    kernel.CloseHandle.argtypes=[w.HANDLE]; kernel.CloseHandle.restype=w.BOOL
    job=kernel.CreateJobObjectW(None,None)
    if not job: raise ctypes.WinError(ctypes.get_last_error())
    limits=Extended(); limits.basic.flags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    process=None
    try:
        if not kernel.SetInformationJobObject(job,9,ctypes.byref(limits),ctypes.sizeof(limits)): raise ctypes.WinError(ctypes.get_last_error())
        process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.PIPE,text=True)
        if not kernel.AssignProcessToJobObject(job,int(process._handle)): raise ctypes.WinError(ctypes.get_last_error())
        process._owned_job=(kernel,job)
        process.stdin.write('OWNED_JOB_READY\n'); process.stdin.flush(); process.stdin.close()
        return process
    except BaseException:
        # Root has not received handshake, so cannot spawn any descendants.
        if process is not None and process.poll() is None: process.kill(); process.wait(timeout=15)
        kernel.CloseHandle(job); raise


def cleanup_owned_tree(process):
    kernel,job=process._owned_job
    if job is None: return
    try:
        if not kernel.TerminateJobObject(job,1):
            import ctypes
            raise ctypes.WinError(ctypes.get_last_error())
        process.wait(timeout=15)
    finally:
        kernel.CloseHandle(job); process._owned_job=(kernel,None)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true'); parser.add_argument('--approval',type=Path); parser.add_argument('--parent-deadline',type=float,help=argparse.SUPPRESS); parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parent_started=time.perf_counter(); parent_start_utc=datetime.now(timezone.utc).isoformat()
    args=parser.parse_args()
    if args.worker and sys.stdin.readline().strip()!='OWNED_JOB_READY': raise RuntimeError('Worker requires owned-job handshake')
    config=read(CONFIG); report,rows,train,weights=plan(config)
    if not args.execute:
        print(json.dumps(report,indent=2)); return
    if not args.approval: raise ValueError('External approval required')
    approved(read(args.approval),report['closure'])
    if not args.worker:
        deadline=parent_started+config['resources']['parent_hard_wall_seconds']
        receipt=ROOT/'docs/local/r07-2026-12-06'/f"{config['run_name']}-parent-receipt.json"
        process=None; error=None; result=None
        write(receipt,{'start_utc':parent_start_utc,'status':'running','prior_charge_seconds':236,'new_attempt_limit_seconds':3364})
        try:
            process=start_owned([sys.executable,'-m','scripts.maize_field_development','--execute','--worker','--approval',str(args.approval.resolve()),'--parent-deadline',str(deadline)])
            result=process.wait(timeout=max(0,deadline-time.perf_counter()))
            if result: raise RuntimeError('Worker exit code '+str(result))
        except BaseException as failure:
            error=repr(failure); raise
        finally:
            try:
                if process is not None: cleanup_owned_tree(process)
            finally:
                write(receipt,{'start_utc':parent_start_utc,'end_utc':datetime.now(timezone.utc).isoformat(),
                    'elapsed_seconds':time.perf_counter()-parent_started,'prior_charge_seconds':236,
                    'total_charged_seconds':236+time.perf_counter()-parent_started,'new_attempt_limit_seconds':3364,
                    'owned_worker_pid':process.pid if process else None,'worker_returncode':result,
                    'status':'failed' if error else 'completed','error':error,'retry':False})
        return
    if args.parent_deadline is None: raise ValueError('Worker requires parent deadline')
    execute(config,report,rows,train,weights,args.parent_deadline)


def field_validation(model, loader, labels, budget):
    import torch
    from ml.agrivision_ml.train import metrics
    predictions=[]; offset=0
    matrix=torch.zeros((len(labels),len(labels)),dtype=torch.int64)
    accepted=torch.zeros_like(matrix); groups={}; perclass=[0]*len(labels)
    model.eval()
    with torch.no_grad():
        for images,truth in loader:
            logits=budget.step('validation_forward',lambda:model(images.cuda()).float().cpu())
            if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite validation')
            scores=logits.softmax(1).sort(descending=True).values
            pred=logits.argmax(1); keep=(scores[:,0]>=.7)&((scores[:,0]-scores[:,1])>=.12)
            for j,(y,p,k) in enumerate(zip(truth,pred,keep)):
                row=loader.dataset.rows[offset+j]
                predictions.append({'path':row['path'],'sha256':row['sha256'],'label':row['label'],'group':row['group'],'predicted':labels[int(p)],'logits':logits[j].tolist(),'accepted':bool(k)})
                matrix[y,p]+=1
                if k: accepted[y,p]+=1
                else: perclass[int(y)]+=1
            offset+=len(truth)
    value=metrics(matrix.numpy()); value['fixed_rejection']={'threshold':.7,'margin':.12,'coverage':float(accepted.sum()/matrix.sum()),'accepted_accuracy':float(accepted.diag().sum()/accepted.sum()) if accepted.sum() else None,'rejected_by_true_class':perclass}
    value['predictions']=predictions
    return value


class GateEvidence:
    """Persist partial measurements at checkpoints and every ordinary gate exit."""
    def __init__(self, path, memory_snapshot, *, clock=time.perf_counter):
        self.path, self.snapshot, self.clock = Path(path), memory_snapshot, clock
        self.started=clock()
        self.data={'status':'running','single_micro_update_seconds':[],
                   'fp32_val_batch_seconds':[],'projection_seconds':None,
                   'memory':None,'reason':None}

    def checkpoint(self):
        self.data['elapsed_seconds']=self.clock()-self.started
        try: self.data['memory']=self.snapshot()
        except BaseException as error: self.data['memory_snapshot_error']=repr(error)
        temporary=self.path.with_suffix('.tmp')
        write(temporary,self.data); temporary.replace(self.path)

    def __enter__(self):
        self.checkpoint(); return self

    def __exit__(self, kind, error, traceback):
        self.data['status']='rejected' if error else 'passed'
        self.data['reason']=repr(error) if error else None
        self.checkpoint()
        return False


def execute(config,report,rows,train,weights,parent_deadline):
    # Imports/model/decode occur only after exact external approval and metadata checks.
    import gc, math, random, shutil
    import numpy as np
    import torch
    import torchvision
    from scripts.radish_development import configure_stage, optimizer_for, accumulated_step, AllowedImages, validation, SharedDeadline
    start=time.perf_counter(); budget=SharedDeadline(start,parent_deadline-start-120,synchronize=torch.cuda.synchronize)
    output=ROOT/config['output']; output.mkdir(parents=True,exist_ok=False)
    def memory_snapshot():
        free,total=torch.cuda.mem_get_info()
        return {'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'whole_gpu_free_bytes':free,'whole_gpu_total_bytes':total}
    def preflight():
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
        if not torch.cuda.is_bf16_supported(including_emulation=False): raise RuntimeError('Native hardware BF16 required')
        free,total=torch.cuda.mem_get_info()
        if total<5.5*2**30 or free<2*2**30 or shutil.disk_usage(ROOT).free<10*10**9: raise RuntimeError('Resource preflight failed')
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        others=other_cuda_pids(processes,os.getpid())
        identity=validate_resident(others,config['resident_exception'])
        evidence.data['resident_identity']=identity; evidence.checkpoint()
    def seed():
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    def load():
        model=torchvision.models.convnext_tiny(weights=None)
        model.load_state_dict(torch.load(ROOT/config['inputs']['pretrained']['path'],map_location='cpu',weights_only=True),strict=True)
        model.classifier[-1]=torch.nn.Linear(model.classifier[-1].in_features,4)
        return model.cuda()
    def memory():
        free,_=torch.cuda.mem_get_info()
        if torch.cuda.max_memory_allocated()>5*2**30 or torch.cuda.max_memory_reserved()>5.5*2**30 or free<512*2**20: raise RuntimeError('Memory gate exceeded')
    def guarded_update(batches,phase,draw_indices=None):
        def observer(value):
            record=dict(value,phase=phase,draw_indices=draw_indices)
            with (output/'numerical-updates.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record)+'\n')
            if phase.startswith('synthetic'):
                evidence.data.setdefault('numeric_updates',[]).append(record); evidence.checkpoint()
        return accumulated_step(model,optimizer,batches,device='cuda',dtype=torch.bfloat16,
                                scaler=None,observer=observer,finite_guard=True)
    try:
        with GateEvidence(output/'synthetic-gate.json',memory_snapshot) as evidence:
            preflight()
            hash_tick=time.perf_counter()
            for row in rows:
                budget.check('development byte hash')
                if digest(ROOT/row['path'])!=row['sha256']: raise ValueError('Development image byte hash mismatch')
            write(output/'byte-hash-verification.json',{'rows':len(rows),'final_rows_hashed':0,'seconds':time.perf_counter()-hash_tick,'all_match':True})
            gate_started=time.perf_counter(); seed(); init_tick=time.perf_counter(); model=load(); torch.cuda.synchronize(); model_init_seconds=time.perf_counter()-init_tick
            evidence.data['measured_model_init_seconds']=model_init_seconds; evidence.checkpoint()
            configure_stage(model,False); optimizer=optimizer_for(model)
            frozen={n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}
            allowed={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            torch.cuda.reset_peak_memory_stats()
            synthetic=[(torch.randn(8,3,320,320),torch.tensor([(i+j)%4 for j in range(8)])) for i in range(4)]
            val_synthetic=[(torch.randn(2,3,320,320),torch.tensor([i%4,(i+1)%4])) for i in range(4)]
            train_times=evidence.data['single_micro_update_seconds']; val_times=evidence.data['fp32_val_batch_seconds']
            torch.cuda.synchronize(); tick=time.perf_counter()
            cold_result=budget.step('synthetic_cold_train',lambda:guarded_update([synthetic[0]],'synthetic_cold_train'))
            torch.cuda.synchronize(); cold_train_seconds=time.perf_counter()-tick
            evidence.data['cold_train_seconds']=cold_train_seconds; evidence.checkpoint()
            if not math.isfinite(cold_result[0]) or cold_result[2]!=1: raise RuntimeError('Cold train nonfinite/skipped step')
            for batch in synthetic:
                torch.cuda.synchronize(); tick=time.perf_counter()
                result=budget.step('synthetic_single_micro_update',lambda: guarded_update([batch],'synthetic_steady_train'))
                torch.cuda.synchronize(); train_times.append(time.perf_counter()-tick); evidence.checkpoint()
                if not math.isfinite(result[0]) or result[2]!=1: raise RuntimeError('Synthetic nonfinite/skipped step')
            result=budget.step('synthetic_effective8_health',lambda: guarded_update([synthetic[0]],'synthetic_effective8_health'))
            if not math.isfinite(result[0]) or result[2]!=1: raise RuntimeError('Synthetic effective8 health failed')
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise RuntimeError('Nonfinite gradient')
            if any(not torch.equal(dict(model.named_parameters())[n].detach().cpu(),v) for n,v in frozen.items()): raise RuntimeError('Frozen parameter changed')
            for prefix in ('features.7.','classifier.'):
                if not any(n.startswith(prefix) and not torch.equal(dict(model.named_parameters())[n].detach().cpu(),v) for n,v in allowed.items()): raise RuntimeError('Allowed stage did not change')
            model.eval()
            with torch.no_grad():
                torch.cuda.synchronize(); tick=time.perf_counter()
                cold_logits=budget.step('synthetic_cold_fp32_validation',lambda:model(val_synthetic[0][0].cuda()).float())
                torch.cuda.synchronize(); cold_val_seconds=time.perf_counter()-tick
                evidence.data['cold_val_seconds']=cold_val_seconds; evidence.checkpoint()
                if not torch.isfinite(cold_logits).all(): raise RuntimeError('Cold FP32 validation nonfinite')
                for images,truth in val_synthetic:
                    torch.cuda.synchronize(); tick=time.perf_counter()
                    logits=budget.step('synthetic_fp32_validation',lambda:model(images.cuda()).float())
                    torch.cuda.synchronize(); val_times.append(time.perf_counter()-tick); evidence.checkpoint()
                    if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite FP32 synthetic validation')
            train_seconds=max(train_times); val_seconds=max(val_times)
            projection=12*(414*train_seconds+462*val_seconds)*1.25+120+2*(cold_train_seconds+cold_val_seconds+model_init_seconds)
            evidence.data.update(train_microbatch_seconds=train_seconds,val_batch_seconds=val_seconds,
                                 projection_seconds=projection,gate_total_seconds=time.perf_counter()-gate_started)
            evidence.checkpoint()
            memory()
            if time.perf_counter()-gate_started>60: raise RuntimeError('Synthetic gate too slow')
            if projection>parent_deadline-time.perf_counter(): raise RuntimeError('Measured projection exceeds remaining budget')
        del model,optimizer,synthetic,val_synthetic,frozen,allowed; gc.collect(); torch.cuda.empty_cache(); seed()
        model=load(); optimizer=optimizer_for(model); model.register_forward_pre_hook(lambda module,args:budget.check('model forward')); optimizer.register_step_pre_hook(lambda opt,args,kwargs:budget.check('optimizer step')); schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=12)
        dataset=AllowedImages(ROOT,train,config['labels'],True)
        vals={role:torch.utils.data.DataLoader(AllowedImages(ROOT,[r for r in rows if r['split']=='val' and r['role']==role],config['labels'],False),batch_size=2,shuffle=False,num_workers=2) for role in ('baseline','field')}
        generator=torch.Generator().manual_seed(42); best=-1.; best_epoch=None; stale=0; epochs=[]; skipped=0; heartbeat=time.perf_counter()
        for epoch in range(12):
            configure_stage(model,epoch<2)
            indices=torch.multinomial(torch.tensor(weights,dtype=torch.double),3306,replacement=True,generator=generator).tolist()
            loader=torch.utils.data.DataLoader(dataset,batch_size=8,sampler=indices,num_workers=2)
            window=[]; draw_counts=Counter((train[i]['label'],train[i]['role'],train[i]['group']) for i in indices)
            def step(window):
                nonlocal skipped, heartbeat, draw_cursor
                value=budget.step('train_window',lambda: guarded_update(window,'train_epoch_'+str(epoch+1)+'_attempt_'+str(len(update_windows)+1),indices[draw_cursor:draw_cursor+sum(len(y) for x,y in window)]))
                if not math.isfinite(value[0]): raise RuntimeError('Nonfinite train loss')
                skipped=skipped+1 if not value[2] else 0
                window_count=sum(len(y) for x,y in window)
                update_windows.append(update_record(len(update_windows)+1,indices,draw_cursor,window_count,value[2]))
                draw_cursor+=window_count
                with (output/'update-attempts.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(update_windows[-1],epoch=epoch+1))+'\n')
                if skipped>=3: raise RuntimeError('Three consecutive skipped optimizer steps')
                memory()
                if time.perf_counter()-heartbeat>=60:
                    print(json.dumps({'heartbeat_elapsed':time.perf_counter()-start,'epoch':epoch+1}),flush=True); heartbeat=time.perf_counter()
                return value
            steps=0; losses=[]; count=0; forwards=0; attempted=0; update_windows=[]; draw_cursor=0
            for batch in loader:
                window.append(batch)
                if len(window)==1:
                    value=step(window); steps+=value[2]; losses.append(value[0]); count+=value[1]; forwards+=len(window); attempted+=1; window=[]
            if window:
                value=step(window); steps+=value[2]; losses.append(value[0]); count+=value[1]; forwards+=len(window); attempted+=1
            metrics={role:field_validation(model,loader,config['labels'],budget) for role,loader in vals.items()}
            memory(); score=metrics['field']['macro_f1']; improved=epoch>=2 and score>best
            if improved:
                best=score; best_epoch=epoch+1; stale=0; torch.save(model.state_dict(),output/'weights.pt')
            elif epoch>=2: stale+=1
            if epoch==1: torch.save(model.state_dict(),output/'epoch2-warmup-weights.pt')
            rates={g['name']:g['lr'] for g in optimizer.param_groups}; schedule.step()
            for role in metrics:
                write(output/f'epoch-{epoch+1}-{role}-predictions.json',metrics[role].pop('predictions'))
            epochs.append({'epoch':epoch+1,'update_windows':update_windows,'optimizer_steps':steps,'attempted_updates':attempted,'train_forward_batches':forwards,'train_forward_examples':count,'mean_train_loss':sum(losses)/count,'learning_rates':rates,'validation':metrics,'draw_indices':indices,'unique_originals':len(set(indices)),'draw_counts':[{'label':k[0],'role':k[1],'group':k[2],'draws':v} for k,v in draw_counts.items()]})
            write(output/'epochs.json',epochs); write(output/'metadata.json',{'labels':config['labels'],'input_size':320,'resize':'letterbox','normalization':'imagenet','architecture':'convnext_tiny','development_only':True,'validated':False,'field_verified':False,'best_epoch':best_epoch,'best_field_macro_f1':best,'closure':report['closure']})
            budget.check('writes completed')
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>3*2**30: raise RuntimeError('Output cap')
            print(json.dumps({'epoch':epoch+1,'field_macro_f1':score,'elapsed':time.perf_counter()-start}),flush=True)
            if stale>=4: break
        write(output/'result.json',{'status':'development_complete','epochs':len(epochs),'best_epoch':best_epoch,'best_field_macro_f1':best,'elapsed':time.perf_counter()-start,'limitations':report['audit']['limitation']})
    except BaseException as error:
        write(output/'failure.json',{'error':repr(error),'elapsed':time.perf_counter()-start}); raise


if __name__=='__main__': main()
