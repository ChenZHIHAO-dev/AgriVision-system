"""Future gated crop20 runtime. Import is stdlib-only; never launched by prepare.

No CLI execution entry point is enabled until independent implementation and
resource conditions are closed. These functions are reviewable runtime code,
not permission to decode, instantiate a model, use GPU or fit even on CPU.
"""
import collections
import json
from pathlib import Path
import time

from scripts.crop20_development import (ROOT, ZipDataset, cache_key, digest, load,
                                restore_encoder, sampling_weights)


def require_execution_receipts(prepared, execution_receipt, resource_receipt):
    prepared = Path(prepared)
    execution, resource = load(execution_receipt), load(resource_receipt)
    if execution.get('decision') != 'execution_approved' or resource.get('decision') != 'resource_approved':
        raise PermissionError('Independent execution and resource approval required')
    if not resource.get('maize_completed') or resource.get('gpu_probe_authorized') is not True:
        raise PermissionError('Maize completion/resource gate missing')
    for name in ('manifest.json','labels.json','preflight.json','relations.json','credits.json','exclusions.json','sourcegraph-audit.json'):
        if execution.get('prepared_sha256',{}).get(name) != digest(prepared/name):
            raise ValueError('Execution receipt does not bind exact prepared bytes')
    files=set(load(ROOT/'configs/experiments/crop20-20261206.json')['runtime_dependencies'])
    files.update(('scripts/crop20_development.py','scripts/crop20_runtime.py','scripts/crop20_metrics.py','scripts/crop20_launch.py','configs/experiments/crop20-20261206.json'))
    for file in files:
        if execution.get('code_sha256',{}).get(file) != digest(ROOT/file):
            raise ValueError('Executor identity changed')
    for p in load(prepared/'preflight.json')['parents']:
        amendment=execution.get('prepared_parent_amendments',{}).get(p['path'])
        if amendment is not None and p['path'] not in {'scripts/crop20_development.py','scripts/crop20_runtime.py','configs/experiments/crop20-20261206.json'}:
            raise ValueError('Only explicit new executor/config amendments permitted')
        if digest(ROOT/p['path']) != (amendment or p['sha256']):
            raise ValueError('Bound parent changed')
    if load(prepared/'preflight.json')['conflicts']:
        raise ValueError('Unresolved final/role conflicts')
    if load(prepared/'sourcegraph-audit.json')['candidate_role_conflicts']:
        raise ValueError('Source graph conflict unresolved')
    graph=load(prepared/'sourcegraph-audit.json')['graph_evidence']
    if digest(ROOT/graph['path'])!=graph['sha256']:
        raise ValueError('Frozen source graph audit evidence changed')
    return execution, resource


def extract_once(prepared, execution_receipt, resource_receipt, evidence, deadline):
    """One float32 deterministic pass; one cache; no test/stress truth fitting."""
    execution, resource = require_execution_receipts(prepared, execution_receipt, resource_receipt)
    gpu_started=time.perf_counter()
    import torch
    from torch import nn
    import statistics
    from scripts.maize_field_development import other_cuda_pids, validate_resident
    import subprocess,os,shutil
    config = load(ROOT/'configs/experiments/crop20-20261206.json')
    rr = load(Path(prepared)/'manifest.json')
    labels = load(Path(prepared)/'labels.json')['labels']
    allowed = {'old_train','old_val','new_train','rtx_descriptive','rtx_stress'}
    if any(r['role'] not in allowed for r in rr):
        raise ValueError('Protected/unknown role in feature manifest')
    key = cache_key(config['recipe']['teacher_weights_sha256'],execution['code_sha256'],rr)
    directory = ROOT/'.cache/crop20'/key
    if directory.exists():
        raise FileExistsError('No automatic cache retry/reuse; preserve existing evidence')
    directory.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    evidence['stage']='resource_gate';evidence.checkpoint()
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    evidence['resident']=validate_resident(other_cuda_pids(processes,os.getpid()),{'pid':37364,'name':'HipsDaemon'})
    free,total=torch.cuda.mem_get_info()
    evidence['initial_memory']={'free':free,'total':total}
    evidence.checkpoint()
    if free<3*2**30 or total<5.5*2**30 or shutil.disk_usage(ROOT).free<10*10**9:
        raise RuntimeError('Fixed initial memory/disk gate rejected')
    teacher = ROOT/config['recipe']['teacher_bundle']
    model, b0, meta = restore_encoder(teacher, config['recipe']['teacher_weights_sha256'],labels)
    model.to('cuda').eval()
    synthetic=torch.zeros((8,3,224,224),device='cuda',dtype=torch.float32)
    timings=[]
    with torch.inference_mode():
        for i in range(5):
            stamp=time.perf_counter();model(synthetic);torch.cuda.synchronize()
            if i>=2:timings.append(time.perf_counter()-stamp)
            evidence['fp32_fixed_shape_batch_seconds']=timings;evidence.checkpoint()
    prediction=statistics.median(timings)*((len(rr)+7)//8)*1.5
    evidence['gpu_feature_forecast_seconds']=prediction;evidence.checkpoint()
    if prediction>6600 or time.perf_counter()+prediction+3600>deadline-30:
        raise RuntimeError('Fixed FP32 forecast exceeds approved combined allowance')
    free,_=torch.cuda.mem_get_info()
    evidence['profile_memory']={'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),'free':free};evidence.checkpoint()
    if torch.cuda.max_memory_allocated()>5*2**30 or torch.cuda.max_memory_reserved()>5.5*2**30 or free<512*2**20:
        raise RuntimeError('Fixed peak memory gate rejected')
    del synthetic
    dataset = ZipDataset(rr)
    # Fixed opaque-byte IO profile spans all three source families, no split search.
    profile_start=time.perf_counter();profile={}
    for family,predicate in [('old',lambda r:r['role'].startswith('old_')),('dc5',lambda r:r['role']=='new_train'),('rtx',lambda r:r['role'].startswith('rtx_'))]:
        selected=[r for r in rr if predicate(r)];stamp=time.perf_counter()
        for row in selected[:8]:dataset.read_bytes(row)
        elapsed=time.perf_counter()-stamp
        profile[family]={'sampled':min(8,len(selected)),'seconds':elapsed,'rows':len(selected),'raw_io_forecast_seconds':elapsed/min(8,len(selected))*len(selected)*1.5}
        evidence['raw_io_profile']=profile;evidence.checkpoint()
    io_seconds=time.perf_counter()-profile_start
    if io_seconds>120 or sum(x['raw_io_forecast_seconds'] for x in profile.values())>1800:
        dataset.close();raise RuntimeError('Fixed raw IO profile gate rejected')
    features=[]; start=time.monotonic(); forecast=None
    try:
        with torch.inference_mode():
            for offset in range(0,len(rr),8):
                stamp=time.perf_counter()
                x=torch.stack([dataset[i][0] for i in range(offset,min(offset+8,len(rr)))]).cuda()
                io_seconds+=time.perf_counter()-stamp
                vector=model(x).float().cpu().clone()
                evidence['decoded_rows']=offset+len(x);evidence['io_decode_seconds']=io_seconds
                evidence['stage']='features';evidence.checkpoint()
                if io_seconds>1800 or time.perf_counter()>deadline-30 or time.perf_counter()-gpu_started>7200:
                    raise RuntimeError('Shared IO/GPU/parent budget exceeded')
                if offset==0:
                    # Same head and complete model forward path: exact pre-logit API.
                    model.head=b0.to('cuda')
                    direct=model(x).float().cpu()
                    model.head=nn.Identity()
                    b0.cpu()
                    torch.testing.assert_close(b0(vector),direct,rtol=1e-4,atol=1e-4)
                    forecast=(time.monotonic()-start)*((len(rr)+7)//8)
                    if forecast>7200:
                        raise RuntimeError('First batch forecast exceeds independently approved allowance')
                features.append(vector)
                if time.monotonic()-start>7200:
                    raise RuntimeError('Feature wall budget exceeded; no retry')
    finally:
        dataset.close()
    if digest(teacher/'weights.pt')!=config['recipe']['teacher_weights_sha256']:
        raise RuntimeError('Teacher changed')
    torch.save({'features':torch.cat(features),'B0_head':b0.state_dict(),'labels':labels,
                'manifest_sha256':digest(Path(prepared)/'manifest.json'),'key':key,
                'forecast_seconds':forecast},directory/'features.pt')
    side={'sha256':digest(directory/'features.pt'),'key':key,'io_decode_seconds':io_seconds,'gpu_stage_seconds':time.perf_counter()-gpu_started}
    (directory/'features-identity.json').write_text(json.dumps(side),encoding='utf8')
    evidence['features_identity']=side;evidence.checkpoint()
    return directory/'features.pt'


def fit_fixed_heads(prepared, features_path, execution_receipt, resource_receipt, output, evidence, deadline):
    """Two fixed final-epoch CPU heads. No search, validation selection or calibration."""
    require_execution_receipts(prepared,execution_receipt,resource_receipt)
    import torch
    from torch import nn
    config=load(ROOT/'configs/experiments/crop20-20261206.json')
    rr=load(Path(prepared)/'manifest.json'); labels=load(Path(prepared)/'labels.json')['labels']
    side=load(Path(features_path).with_name('features-identity.json'))
    if digest(features_path)!=side['sha256']:
        raise ValueError('Feature payload SHA changed')
    cache=torch.load(features_path,map_location='cpu',weights_only=True)
    if cache['manifest_sha256']!=digest(Path(prepared)/'manifest.json') or cache['labels']!=labels:
        raise ValueError('Feature identity mismatch')
    execution=load(execution_receipt)
    if cache['key'] != cache_key(config['recipe']['teacher_weights_sha256'],execution['code_sha256'],rr):
        raise ValueError('Feature code/encoder/preprocessing key mismatch')
    output=Path(output)
    if output.resolve()!= (ROOT/config['output']).resolve() or output.exists():
        raise FileExistsError('Only fresh declared experiment output permitted')
    output.mkdir(parents=True); start=time.monotonic(); torch.set_num_threads(2)
    x=cache['features'];y=torch.tensor([labels.index(r['label']) for r in rr])
    teacher=ROOT/config['recipe']['teacher_bundle']
    frozen, b0, meta=restore_encoder(teacher,config['recipe']['teacher_weights_sha256'],labels)
    original_backbone={k:v.clone() for k,v in frozen.state_dict().items()}
    torch.save({'logits':b0(x),'rows':rr},output/'B0-logits.pt')
    all_logits={'B0':b0(x).detach().tolist()}
    for name,nclass,roles,draws in [('H16',16,{'old_train'},3416),('H20',20,{'old_train','new_train'},6051)]:
        ids=[i for i,r in enumerate(rr) if r['role'] in roles]
        trainrows=[rr[i] for i in ids];idx=torch.tensor(ids)
        weights=torch.tensor(sampling_weights(trainrows),dtype=torch.float64)
        torch.manual_seed(42);head=nn.Linear(x.shape[1],nclass)
        opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
        generator=torch.Generator().manual_seed(42); ledger=[]
        for epoch in range(20):
            selected=torch.multinomial(weights,draws,replacement=True,generator=generator)
            counts=collections.Counter(selected.tolist())
            ledger.append({'epoch':epoch+1,'image_draws':dict(counts),'updates':(draws+127)//128,'unique_drawn':len(counts),'repeated_draws':draws-len(counts)})
            for batch in selected.split(128):
                logits=head(x[idx[batch]]);loss=nn.functional.cross_entropy(logits,y[idx[batch]])
                opt.zero_grad();loss.backward();opt.step()
                evidence['stage']=name;evidence['head_epoch']=epoch+1;evidence['head_seconds']=time.monotonic()-start;evidence.checkpoint()
                if time.monotonic()-start+side['io_decode_seconds']>3300 or time.perf_counter()>deadline-30:
                    raise RuntimeError('CPU head budget exceeded; preserve failed run')
        head.eval();bundle=output/name/'bundle';bundle.mkdir(parents=True)
        frozen.head=head
        if any(not torch.equal(v,frozen.state_dict()[k]) for k,v in original_backbone.items()):
            raise RuntimeError('Encoder mutated')
        state=frozen.state_dict();torch.save(state,bundle/'weights.pt')
        frozen.head=nn.Identity()
        # Strict inference reconstruction and synthetic batch/single parity.
        from ml.agrivision_ml.model import build_model
        restored=build_model('dinov2_vitb14_reg4',nclass,pretrained=False,input_size=224).eval()
        restored.load_state_dict(torch.load(bundle/'weights.pt',map_location='cpu',weights_only=True),strict=True)
        sample=torch.linspace(-1,1,2*3*224*224).reshape(2,3,224,224)
        with torch.inference_mode():
            predicted=restored(sample)
            single=torch.cat([restored(sample[i:i+1]) for i in range(2)])
            torch.testing.assert_close(predicted,single,rtol=1e-4,atol=1e-4)
            torch.testing.assert_close(predicted,head(frozen(sample)),rtol=1e-4,atol=1e-4)
        evidence[name+'_bundle_parity']={'strict':True,'synthetic_batch_single':True,'feature_bundle':True};evidence.checkpoint()
        del restored
        metadata={**meta,'labels':labels[:nclass],'label_names':{l:l for l in labels[:nclass]},
                  'development_only':True,'validated':False,'field_verified':False,'release_stage':'development',
                  'version':config['run_name']+'-'+name,'method':'fixed_adapted_encoder_linear_head',
                  'weights_sha256':digest(bundle/'weights.pt'),'temperature':1.,'threshold':.95,'margin':.25,
                  'training_config':config,'manifest_sha256':digest(Path(prepared)/'manifest.json')}
        metadata.pop('validation',None);metadata.pop('calibration',None)
        (bundle/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        torch.save({'logits':head(x).detach(),'rows':rr,'draw_ledger':ledger},output/name/'final-logits.pt')
        all_logits[name]=head(x).detach().tolist()
    from scripts.crop20_metrics import report
    scenes=load(Path(prepared)/'relations.json')['candidate_scene_lists_not_confirmed']
    (output/'development-metrics.json').write_text(json.dumps(report(all_logits,rr,labels,scenes),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    if digest(teacher/'weights.pt')!=config['recipe']['teacher_weights_sha256']:
        raise RuntimeError('Teacher changed after fits')
    evidence['head_seconds']=time.monotonic()-start;evidence.checkpoint()
    if evidence['head_seconds']+side['io_decode_seconds']>3600 or time.perf_counter()>deadline-30:
        raise RuntimeError('Final save/parity/metrics exceeds CPU/parent budget')
    return output
