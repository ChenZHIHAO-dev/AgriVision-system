"""One independently gated CPU R20 extension; stdlib-only planning/fixtures.

Does not modify or re-execute the original crop20 pipeline. Actual tensor loads,
head steps and vision model reconstruction exist only in the approved worker.
"""
import time
STARTED=time.perf_counter()
import argparse
import collections
import ctypes
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile

from scripts.crop20_development import ROOT,digest,load,cache_key,sampling_weights
from scripts.crop20_metrics import report as original_report
from scripts.maize_field_development import start_owned,cleanup_owned_tree

CONFIG=ROOT/'configs/experiments/crop20-retained-head-20261206.json'


def write(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)


def chunks(n,batch=128):
    return [min(batch,n-i) for i in range(0,n,batch)]


def example_mean(parts):
    return sum(mean*count for mean,count in parts)/sum(count for _,count in parts)


def optimizer_isolation(old,new,optimizer):
    actual=[p for g in optimizer.param_groups for p in g['params']]
    expected=list(new.parameters())
    if len(actual)!=2 or {id(p) for p in actual}!={id(p) for p in expected}:
        raise ValueError('Optimizer must contain exclusively separate new4 weight/bias')
    if any(p.requires_grad or any(p is q for q in actual) for p in old.parameters()):
        raise ValueError('Old16 must be frozen and absent from AdamW')


def r20_metrics(b0,r20,rows,labels,scenes,gates):
    # Original algorithm expects named H16/H20. Use local aliases only, retain
    # exactly its calculations; never rewrite historical files or claim H16 fit.
    raw=original_report({'B0':b0,'H16':b0,'H20':r20},rows,labels,scenes)
    raw['models'].pop('H16');raw['models']['R20']=raw['models'].pop('H20')
    raw['R20_descriptive_warning_only']=raw.pop('H20_descriptive_warning_only')
    candidate=raw['models']['R20'];base=raw['models']['B0']['old_val'];old=candidate['old_val'];new=candidate['rtx_descriptive']
    recall=[r['recall_delta'] for r in candidate['retention']['per_class_integer_deltas']]
    raw['frozen_pilot_gates']={
        'old_joint_retention':old['macro_f1_present']>=base['macro_f1_present']-gates['old_macro_f1_max_drop'] and all(v>=-gates['old_class_recall_max_drop'] for v in recall),
        'new_descriptive_only':new['macro_f1_present']>=gates['new_macro_f1_min'] and all(r['recall']>=gates['new_class_recall_min'] for r in new['per_class'] if r['support']),
        'unknown_unmeasured':True,'release_authorized':False,'all_evidence_reused_development':True}
    # Supplement original perclass P/R/F1 with fixed-policy accepted errors.
    val=[r for r in rows if r['role']=='old_val']
    for section in (raw['models']['B0'],candidate):
        m=section['old_val'];section['old_perclass_acceptance']={l:{'accepted':sum(a and r['label']==l for r,a in zip(val,m['accepts'])),
            'accepted_errors':sum(a and r['label']==l and labels[p]!=l for r,a,p in zip(val,m['accepts'],m['predictions']))} for l in labels[:16]}
    return raw


def closure(config):
    return {p:digest(ROOT/p) for p in config['bound_files']}


def validate(config,approval):
    if approval.get('decision')!='APPROVE_EXACT_R20_EXECUTION' or approval.get('closure')!=closure(config):
        raise PermissionError('Independent exact R20 execution closure absent or changed')
    if approval.get('config_sha256')!=digest(CONFIG):raise ValueError('R20 config changed')
    if config['gates']!={'old_macro_f1_max_drop':.01,'old_class_recall_max_drop':.05,'new_macro_f1_min':.80,'new_class_recall_min':.70,'temperature':1.,'threshold':.95,'margin':.25,'B0_legacy_temperature':.9}:
        raise ValueError('Original pilot gates changed')
    proposal=load(ROOT/config['proposal'])
    for key in ('cache','cache_sidecar'):
        expected=proposal['inputs']['cache_payload_sha256' if key=='cache' else 'cache_sidecar_sha256']
        if digest(ROOT/proposal['inputs'][key])!=expected:raise ValueError('Cache identity changed')
    if digest(ROOT/proposal['inputs']['prepared']/'manifest.json')!=proposal['inputs']['manifest_sha256']:
        raise ValueError('Role manifest changed')
    out=ROOT/config['output']
    if out.exists():raise FileExistsError('R20 output already exists')
    with zipfile.ZipFile(ROOT/'artifacts/history.zip') as z:
        if any(config['run_name'] in n for n in z.namelist()):raise FileExistsError('Archived run collision')
    return proposal


def available_ram():
    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]
    status=Status();status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):raise OSError('Host RAM query failed')
    return status.avail_phys


def process_memory():
    """Only this process, no enumeration or other-process handles."""
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    counters=Counters();counters.cb=ctypes.sizeof(counters)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.WinDLL('psapi',use_last_error=True)
    api.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):raise ctypes.WinError(ctypes.get_last_error())
    return {'rss_bytes':counters.WorkingSetSize,'peak_rss_bytes':counters.PeakWorkingSetSize,'available_ram_bytes':available_ram()}


def memory_gate(snapshot,minimum):
    if snapshot['available_ram_bytes']<minimum:raise RuntimeError('R20 RAM guardrail rejected')


def digest_record(key,shape,dtype,payload):
    """Payload may be a zero-copy contiguous byte memoryview (no byte copy)."""
    return {'key':key,'shape':list(shape),'dtype':str(dtype),'byteorder':sys.byteorder,
            'sha256':hashlib.sha256(payload).hexdigest()}


def encoder_digest(model):
    """Includes duplicate aliases and nonpersistent buffers; no full state clone.

    Only the currently iterated noncontiguous/non-CPU tensor may need a temporary
    contiguous CPU allocation. All byte views/temporaries die each iteration.
    """
    import torch
    result=[]
    for kind,iterator in [('parameter',model.named_parameters(remove_duplicate=False)),('buffer',model.named_buffers(remove_duplicate=False))]:
        for key,tensor in iterator:
            if key=='head' or key.startswith('head.'):continue
            temporary=tensor.detach().cpu().contiguous()
            byte_tensor=temporary.reshape(-1).view(torch.uint8)
            array=byte_tensor.numpy();view=memoryview(array).cast('B')
            result.append(digest_record(kind+':'+key,tensor.shape,tensor.dtype,view))
            del view,array,byte_tensor,temporary
    return result


def assert_digest(expected,actual):
    if expected!=actual:raise RuntimeError('Encoder tensor identity/order/shape/dtype/bytes changed')


def wall_ledger(prior,new):
    return {'prior_attempt_seconds':prior,'new_elapsed_seconds':new,'total_charged_seconds':prior+new,'lifetime_limit_seconds':600}


def numeric_package_gate(metrics):
    gates=metrics['frozen_pilot_gates']
    return gates['old_joint_retention'] and gates['new_descriptive_only']


def state_digest(state):
    import torch
    records=[]
    for key,tensor in state.items():
        if key.startswith('head.'):continue
        temporary=tensor.detach().cpu().contiguous()
        byte_tensor=temporary.reshape(-1).view(torch.uint8);array=byte_tensor.numpy();view=memoryview(array).cast('B')
        records.append(digest_record(key,tensor.shape,tensor.dtype,view))
        del view,array,byte_tensor,temporary
    return records


def mapped_load(torch,path):
    # Unsupported mmap/legacy format fails closed; no eager fallback.
    return torch.load(path,map_location='cpu',weights_only=True,mmap=True)


def package_candidate(config,proposal,head,old_state,labels,output,checkpoint):
    import torch
    from torch import nn
    teacher=ROOT/proposal['inputs']['teacher']
    checkpoint('pre_teacher_mmap');state=mapped_load(torch,teacher/'weights.pt');checkpoint('post_teacher_mmap')
    if not torch.equal(state['head.weight'],old_state['weight']) or not torch.equal(state['head.bias'],old_state['bias']):raise RuntimeError('Mapped teacher old16 differs')
    original=state_digest(state)
    # Mapping storage is never written; replace only dictionary head references.
    state['head.weight']=head.weight.detach().clone();state['head.bias']=head.bias.detach().clone()
    bundle=output/'package-pending';bundle.mkdir();checkpoint('pre_mapped_save')
    torch.save(state,bundle/'weights.pt');checkpoint('post_mapped_save');assert_digest(original,state_digest(state))
    del state;gc.collect()
    checkpoint('pre_saved_mmap');saved=mapped_load(torch,bundle/'weights.pt');checkpoint('post_saved_mmap')
    assert_digest(original,state_digest(saved))
    if not torch.equal(saved['head.weight'],head.weight) or not torch.equal(saved['head.bias'],head.bias):raise RuntimeError('Saved20 head differs')
    del saved;gc.collect()
    # All teacher/cache mappings are gone; construct exactly one ordinary20 model.
    checkpoint('pre_strict_construct')
    from ml.agrivision_ml.model import build_model
    strict=build_model('dinov2_vitb14_reg4',20,pretrained=False,input_size=224).eval();checkpoint('post_strict_construct')
    checkpoint('pre_strict_mmap');saved=mapped_load(torch,bundle/'weights.pt');checkpoint('post_strict_mmap')
    strict.load_state_dict(saved,strict=True);del saved;gc.collect();checkpoint('post_strict_load')
    # This state view shares model storage; per-tensor hash temporaries only.
    assert_digest(original,state_digest(strict.state_dict()))
    if not torch.equal(strict.head.weight[:16],old_state['weight']) or not torch.equal(strict.head.bias[:16],old_state['bias']):raise RuntimeError('Strict old rows changed')
    image=torch.linspace(-1,1,2*3*224*224).reshape(2,3,224,224)
    with torch.inference_mode():
        direct=strict(image);single=torch.cat([strict(image[i:i+1]) for i in range(2)])
        torch.testing.assert_close(direct,single,rtol=1e-4,atol=1e-4)
        strict_head=strict.head;strict.head=nn.Identity();features=strict(image)
        torch.testing.assert_close(direct,head(features),rtol=1e-4,atol=1e-4);strict.head=strict_head
    assert_digest(original,state_digest(strict.state_dict()));checkpoint('post_strict_parity')
    meta=load(teacher/'metadata.json')
    metadata={k:v for k,v in meta.items() if k not in {'validation','calibration','training_config','train_counts','optimizer','parameter_counts'}}
    metadata.update(labels=labels,label_names={l:l for l in labels},method='R20_frozen_adapted_encoder_and_trained_B0_rows_new4_only',development_only=True,validated=False,field_verified=False,release_stage='development',version=config['run_name'],temperature=1.,threshold=.95,margin=.25,weights_sha256=digest(bundle/'weights.pt'),training_config=config,strict_synthetic_parity=True)
    if digest(teacher/'weights.pt')!=proposal['inputs']['teacher_weights_sha256']:raise RuntimeError('Teacher changed')
    write(bundle/'metadata.json',metadata);checkpoint('package_complete')
    bundle.rename(output/'bundle')


def execute(config,approval,deadline,evidence):
    output=ROOT/config['output'];status={'status':'running','steps':0,'stage':'identity'}
    def checkpoint(stage=None,minimum=None):
        if stage:status['stage']=stage
        status['elapsed_seconds']=time.perf_counter()-STARTED
        status['wall_ledger']=wall_ledger(2,status['elapsed_seconds'])
        snapshot=process_memory();status['memory']=snapshot
        with Path(str(evidence)+'.memory.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps({'stage':status['stage'],'steps':status['steps'],**snapshot,'elapsed_seconds':status['elapsed_seconds']})+'\n')
        status['output_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) if output.exists() else 0
        write(evidence,status)
        memory_gate(snapshot,minimum if minimum is not None else config['resources']['package_phase_min_bytes' if status.get('phase')=='package' else 'fit_phase_min_bytes'])
        if status['output_bytes']>2*2**30 or time.perf_counter()>deadline-20:raise RuntimeError('R20 hard budget/output cap exceeded')
    try:
        checkpoint('start',config['resources']['free_ram_min_bytes']);proposal=validate(config,approval)
        status['free_disk']=shutil.disk_usage(ROOT).free;checkpoint('pre_torch')
        if status['free_disk']<4*2**30:raise RuntimeError('R20 disk resource gate failed')
        import torch
        from torch import nn
        torch.set_num_threads(2)
        checkpoint('post_torch')
        data=load(ROOT/proposal['inputs']['prepared']/'manifest.json');labels=load(ROOT/proposal['inputs']['prepared']/'labels.json')['labels']
        checkpoint('pre_cache');cache=torch.load(ROOT/proposal['inputs']['cache'],map_location='cpu',weights_only=True);x=cache['features'];checkpoint('post_cache')
        side=load(ROOT/proposal['inputs']['cache_sidecar']);prior=load(ROOT/config['original_execution'])
        if x.dtype!=torch.float32 or tuple(x.shape)!=(6877,768) or not torch.isfinite(x).all():raise ValueError('FP32 finite cache shape changed')
        if cache['labels']!=labels or cache['manifest_sha256']!=proposal['inputs']['manifest_sha256'] or cache['key']!=side['key'] or cache['key']!=cache_key(proposal['inputs']['teacher_weights_sha256'],prior['code_sha256'],data):raise ValueError('Cache preprocessing/order/encoder key mismatch')
        if collections.Counter(r['role'] for r in data)!=collections.Counter({'old_train':3416,'new_train':2635,'old_val':749,'rtx_descriptive':60,'rtx_stress':17}):raise ValueError('Role counts changed')
        # Fit-only consumes the independently verified cached49KB B0 head.
        # No encoder/timm import or teacher tensor load occurs in this stage.
        equality=load(ROOT/config['B0_teacher_equality_receipt'])
        if equality['teacher']!=proposal['inputs']['teacher']+'/weights.pt' or equality['cache']!=proposal['inputs']['cache'] or equality['cache_B0_matches_teacher'] is not True or equality['mmap_used'] is not True or equality['eager_fallback'] is not False or {r['name'] for r in equality['checks']}!={'weight','bias'} or not all(r['equal'] for r in equality['checks']):
            raise ValueError('Independent cached B0-to-teacher equality evidence absent')
        cached_head=cache['B0_head']
        if set(cached_head)!={'weight','bias'} or tuple(cached_head['weight'].shape)!=(16,768) or tuple(cached_head['bias'].shape)!=(16,) or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in cached_head.values()):raise ValueError('Invalid cached B0 head')
        for record in equality['checks']:
            tensor=cached_head[record['name']];view=memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).cast('B')
            if hashlib.sha256(view).hexdigest()!=record['bytes_sha256']:raise ValueError('Cached small head independent byte digest mismatch')
            del view
        checkpoint('pre_small_head');old=nn.Linear(768,16);old.load_state_dict(cached_head,strict=True);old.requires_grad_(False).eval();checkpoint('post_small_head')
        old_state={k:v.clone() for k,v in old.state_dict().items()}
        torch.manual_seed(42);template=nn.Linear(768,20)
        new=nn.Linear(768,4)
        with torch.no_grad():new.weight.copy_(template.weight[16:]);new.bias.copy_(template.bias[16:])
        del template
        optimizer=torch.optim.AdamW(new.parameters(),lr=.001,weight_decay=.0001);optimizer_isolation(old,new,optimizer)
        ids=[i for i,r in enumerate(data) if r['role'] in {'old_train','new_train'}];train=[data[i] for i in ids]
        weights=torch.tensor(sampling_weights(train),dtype=torch.float64);index=torch.tensor(ids);y=torch.tensor([labels.index(r['label']) for r in data]);generator=torch.Generator().manual_seed(42)
        checkpoint('post_head_optimizer_allocations')
        output.mkdir(parents=True,exist_ok=False);ledger=[]
        for epoch in range(20):
            drawn=torch.multinomial(weights,6051,replacement=True,generator=generator);parts=[]
            for batch in drawn.split(128):
                checkpoint('pre_update')
                xx=x[index[batch]];logits=torch.cat((old(xx),new(xx)),dim=1)
                loss=nn.functional.cross_entropy(logits,y[index[batch]],reduction='mean')
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite R20 loss')
                optimizer.zero_grad();loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in new.parameters()):raise RuntimeError('Nonfinite R20 gradient')
                optimizer_isolation(old,new,optimizer);optimizer.step()
                if any(not torch.isfinite(p).all() for p in new.parameters()):raise RuntimeError('Nonfinite new4 parameters after step')
                if any(not torch.equal(v,old.state_dict()[k]) for k,v in old_state.items()):raise RuntimeError('B0 old16 changed')
                parts.append((float(loss.detach()),len(batch)));status['steps']+=1;checkpoint('fit')
            ledger.append({'epoch':epoch+1,'draws':6051,'updates':48,'tail':35,'per_image_draw_counts':dict(collections.Counter(drawn.tolist())),'train_manifest_indices':ids,'example_mean_loss':example_mean(parts)})
        if status['steps']!=960:raise RuntimeError('Fixed step count mismatch')
        checkpoint('pre_logits');
        with torch.inference_mode():b0=old(x);r20=torch.cat((b0,new(x)),dim=1)
        checkpoint('post_logits')
        if not torch.equal(b0,r20[:,:16]):raise RuntimeError('Conditional16 logits changed')
        head=nn.Linear(768,20)
        with torch.no_grad():head.weight.copy_(torch.cat((old.weight,new.weight)));head.bias.copy_(torch.cat((old.bias,new.bias)))
        with torch.inference_mode():torch.testing.assert_close(head(x),r20,rtol=1e-4,atol=1e-4)
        if not torch.equal(head.weight[:16],old_state['weight']) or not torch.equal(head.bias[:16],old_state['bias']):raise RuntimeError('Export old16 changed')
        # Research artifacts and all metrics are unconditional, preceding package selection.
        torch.save({'head':head.state_dict(),'labels':labels,'development_only':True,'validated':False,'field_verified':False,'artifact_kind':'standalone_head_not_inference_bundle'},output/'head-state.pt')
        torch.save({'B0':b0,'R20':r20,'rows':data},output/'logits.pt');write(output/'draw-ledger.json',ledger)
        status.update(fit_completed=True,package_status='package_pending');write(output/'fit-only-metadata.json',dict(status,development_only=True,validated=False,field_verified=False,artifact_kind='standalone_head_not_inference_bundle'))
        scenes=load(ROOT/proposal['inputs']['prepared']/'relations.json')['candidate_scene_lists_not_confirmed']
        metrics=r20_metrics(b0.tolist(),r20.tolist(),data,labels,scenes,config['gates']);write(output/'development-metrics.json',metrics)
        status['metrics_completed']=True;checkpoint('metrics_persisted')
        # Release features/cache/optimizer before even considering teacher mappings.
        del cache,cached_head,x,optimizer,weights,index,y,xx,logits,loss,drawn,batch,new,train
        gc.collect()
        if not numeric_package_gate(metrics):
            status.update(status='completed_no_release',package_status='skipped_numeric_gates');write(output/'package-status.json',status);checkpoint('complete_fit_only');return
        status['phase']='package'
        try:
            checkpoint('package_start',config['resources']['package_start_min_bytes'])
            package_candidate(config,proposal,head,old_state,labels,output,checkpoint)
            status['package_status']='completed'
        except BaseException as package_error:
            status.update(package_status='failed_incomplete',package_error=repr(package_error))
        status['status']='completed_no_release';write(output/'package-status.json',status);write(evidence,status)
    except BaseException as error:
        status.update(status='failed',error=repr(error));write(evidence,status);raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--approval',type=Path,required=True);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--deadline',type=float,help=argparse.SUPPRESS);args=p.parse_args()
    if args.worker and (sys.stdin.readline().strip()!='OWNED_JOB_READY' or args.deadline is None):raise PermissionError('Owned parent required')
    config=load(CONFIG);approval=load(args.approval)
    receipt=ROOT/'docs/local/r07-2026-12-06'/(config['run_name']+('-worker.json' if args.worker else '-parent.json'))
    if args.worker:execute(config,approval,args.deadline,receipt);return
    with receipt.open('x',encoding='utf8') as stream:stream.write('{}')
    deadline=STARTED+config['resources']['parent_hard_wall_seconds'];status={'status':'running','hard_limit_seconds':598,'prior_attempt_seconds':2};write(receipt,status);process=None
    try:
        # Exact hashes/model IO belong inside the owned child and its absolute cap.
        if approval.get('config_sha256')!=digest(CONFIG) or approval.get('decision')!='APPROVE_EXACT_R20_EXECUTION':raise PermissionError('Exact independent approval required')
        # One read-only prelaunch measurement, never repeated as retry policy.
        status['prelaunch_memory']=process_memory();write(receipt,status)
        memory_gate(status['prelaunch_memory'],config['resources']['free_ram_min_bytes'])
        process=start_owned([sys.executable,'-m','scripts.crop20_retained_head','--approval',str(args.approval.resolve()),'--worker','--deadline',str(deadline)])
        result=process.wait(timeout=max(0,deadline-time.perf_counter()-20));status['returncode']=result
        if result:raise RuntimeError('R20 worker failed')
        status['status']='completed_no_release'
    except BaseException as error:status.update(status='failed',error=repr(error));write(receipt,status);raise
    finally:
        try:
            if process is not None:cleanup_owned_tree(process)
        finally:status['elapsed_seconds']=time.perf_counter()-STARTED;status['wall_ledger']=wall_ledger(2,status['elapsed_seconds']);write(receipt,status)


if __name__=='__main__':main()
