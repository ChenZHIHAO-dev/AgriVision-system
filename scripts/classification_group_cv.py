"""p02-c: metadata plan, isolated GPU features, CUDA-free CPU nested fitting.

No final image reads, downloads, backbone training, all-development refit or exports.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
import warnings
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
PACKET=ROOT/'docs/local/v2-2026-12-06-iteration'
PROPOSAL='225a63ae7f9d0de6095c164db047ed133f2a6e4b4460cc871c141278db50b0e2'
WEIGHTS={'convnext_tiny':('convnext_tiny-983f1562.pth','983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'),
 'convnext_small':('convnext_small-0c510722.pth','0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a')}
FLAGS={'development_only':True,'validated':False,'field_verified':False,'activated':False}

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def csvrows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def object_sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def contained(root,path):
    p=(Path(root)/path).resolve()
    if not p.is_relative_to(Path(root).resolve()):raise ValueError('Path escapes data root')
    return p

def component_allowlist(rows,sources,confirmed=(),unresolved=()):
    """Pure metadata closure using shared raw/prepared SHA nodes and declared groups."""
    if unresolved:raise ValueError('Unresolved cross-boundary identities require independent review')
    source={r['path']:r for r in sources};parents={}
    def find(x):
        parents.setdefault(x,x)
        while parents[x]!=x:
            parents[x]=parents[parents[x]];x=parents[x]
        return x
    def union(a,b):parents[find(a)]=find(b)
    for r in rows:
        s=source[r['path']]
        if any(s[k]!=r[k] for k in ('label','split','group')) or not s.get('source_sha256'):
            raise ValueError('Source/manifest identity mismatch')
        union('sha:'+r['sha256'],'sha:'+s['source_sha256'])
        union('sha:'+r['sha256'],'group:'+r['group'])
        if s.get('source_group') and s['source_group']!='unknown':
            union('sha:'+r['sha256'],'source-group:'+s['source_group'])
    for a,b in confirmed:union('sha:'+a,'sha:'+b)
    finals={find('sha:'+r['sha256']) for r in rows if r['split']=='test'}
    kept=[];excluded=[]
    for r in rows:
        if r['split'] not in ('train','val'):continue
        s=source[r['path']]
        item={**r,'source_sha256':s['source_sha256'],'component':find('sha:'+r['sha256'])}
        (excluded if item['component'] in finals else kept).append(item)
    return kept,excluded

def assert_partition(rows,training,holdout,classes):
    for key in ('group','sha256','source_sha256','component'):
        if {rows[i][key] for i in training}&{rows[i][key] for i in holdout}:
            raise ValueError(f'Partition overlaps {key}')
    if set(training)&set(holdout):raise ValueError('Partition row overlap')
    for indices in (training,holdout):
        if {rows[i]['label'] for i in indices}!=set(classes):raise ValueError('Class-incomplete grouped fold')

def nested_folds(rows,classes):
    from sklearn.model_selection import StratifiedGroupKFold
    y=np.array([r['label'] for r in rows]);groups=np.array([r['component'] for r in rows])
    result=[]
    for fold,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y,groups)):
        assert_partition(rows,tr,va,classes);inner=[]
        for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=42+fold).split(np.zeros(len(tr)),y[tr],groups[tr]):
            it,iv=tr[a].tolist(),tr[b].tolist();assert_partition(rows,it,iv,classes)
            inner.append({'train':it,'holdout':iv})
        result.append({'outer_train':tr.tolist(),'outer_holdout':va.tolist(),'inner':inner})
    return result

def loss_weights(rows,indices,views):
    selected=[rows[i] for i in indices];n=len(selected);classes={r['label'] for r in selected}
    groups={c:{r['group'] for r in selected if r['label']==c} for c in classes}
    counts=Counter((r['label'],r['group']) for r in selected)
    original=np.array([n/(len(classes)*len(groups[r['label']])*counts[r['label'],r['group']]) for r in selected])
    return np.repeat(original/views,views)

def choose(candidates):
    valid=[c for c in candidates if c['converged']]
    if not valid:raise RuntimeError('No fully converged inner candidate; stop comparison')
    return min(valid,key=lambda c:(-c['mean_macro_f1'],c['views'],c['C']))

def view_seed(raw_sha):return (42+int(raw_sha[:16],16))%(2**63-1)

def review_links(directory):
    confirmed=[];unresolved=[];inventory={}
    for path in sorted(directory.glob('*.csv')):
        inventory[str(path.relative_to(ROOT))]=sha(path)
        with path.open(encoding='utf-8-sig',newline='') as f:
            table=csv.DictReader(f)
            if not {'left_sha256','right_sha256','decision'}<=set(table.fieldnames or []):continue
            for r in table:
                if r['decision'] in ('same','same_leaf','duplicate','confirmed_same','confirmed_same_leaf','same_capture'):
                    confirmed.append([r['left_sha256'],r['right_sha256']])
                elif r['decision'] not in ('different','not_same','rejected'):
                    unresolved.append([r['left_sha256'],r['right_sha256']])
    # Unresolved links are not merged; affected scope must be reviewed explicitly.
    return confirmed,unresolved,inventory

def plan(conditions):
    if sha(PACKET/'p02-training-proposal.json')!=PROPOSAL:raise ValueError('Proposal changed')
    facts=load(PACKET/'training-input-facts.json');result={'flags':FLAGS,'crops':{},'encoders':{},
        'proposal_sha256':PROPOSAL,'judgment_sha256':sha(PACKET/'p02-judgment.json'),
        'input_facts_sha256':sha(PACKET/'training-input-facts.json'),'code_sha256':sha(__file__),
        'augmentation_sha256':sha(ROOT/'ml/agrivision_ml/augmentation.py'),
        'python':platform.python_version(),'views':['clean','field1'],'view_seed':'42+int(source_sha[:16],16) mod(2**63-1)',
        'preprocessing':'320 letterbox ImageNet; existing field augmentation, same per-raw seed both encoders',
        'planned_cpu_head_fits':380,'outer_predictions':20,'conditions_snapshot':conditions}
    for crop in ('maize','peanut'):
        base=ROOT/f'data/{crop}/prepared';expected=facts['datasets'][crop]
        for name,key in [('manifest.csv','manifest_sha256'),('labels.json','labels_sha256')]:
            if sha(base/name)!=expected[key]:raise ValueError('Fixed input identity changed')
        rows=csvrows(base/'manifest.csv');sources=csvrows(base/'sources.csv')
        labels=list(load(base/'labels.json')['labels'])
        known,pending,inventory=review_links(ROOT/f'data/{crop}/review')
        if pending:raise ValueError('Unresolved pair-review identities require independent scope review')
        links=known+conditions.get(crop,{}).get('confirmed_sha_links',[])
        kept,excluded=component_allowlist(rows,sources,links,
                                        conditions.get(crop,{}).get('unresolved_cross_boundary_links',[]))
        if excluded:raise ValueError('Final-linked exclusion changes fixed support; independent review required')
        kept=sorted(kept,key=lambda r:r['path'])
        # Plan does not read any image bytes. Features revalidate retained bytes only.
        for r in kept:contained(base/'images',r['path'])
        result['crops'][crop]={'rows':kept,'labels':labels,'folds':nested_folds(kept,labels),
          'manifest_sha256':sha(base/'manifest.csv'),'source_table_sha256':sha(base/'sources.csv'),
          'labels_sha256':sha(base/'labels.json'),'confirmed_links':links,
          'review_inventory':inventory,
          'capture_independence':'unknown biological capture identity; declared groups only',
          'image_count':len(kept),'group_count':len({r['group'] for r in kept}),
          'class_counts':dict(Counter(r['label'] for r in kept)),
          'final_metadata_rows':sum(r['split']=='test' for r in rows),'final_image_bytes_read':0}
    for encoder,(name,digest) in WEIGHTS.items():
        path=ROOT/'.cache/torch/hub/checkpoints'/name
        if sha(path)!=digest:raise ValueError('Official local checkpoint changed')
        result['encoders'][encoder]={'path':str(path),'sha256':digest}
    return result

def cache_identity(recipe,crop,encoder):
    c=recipe['crops'][crop]
    return {'plan_sha256':object_sha(recipe),'encoder_sha256':recipe['encoders'][encoder]['sha256'],
       'row_identity_sha256':object_sha([(r['path'],r['sha256'],r['source_sha256']) for r in c['rows']]),
       'paired_view_sha256':object_sha([(r['source_sha256'],view_seed(r['source_sha256'])) for r in c['rows']]),
       'shape_prefix':[len(c['rows']),2],'augmentation_sha256':recipe['augmentation_sha256']}

def verify_cache(recipe,crop,encoder,directory):
    meta=load(directory/'identity.json')
    if meta['identity']!=cache_identity(recipe,crop,encoder) or sha(directory/'features.npy')!=meta['features_sha256']:
        raise ValueError('Feature cache identity mismatch')
    array=np.load(directory/'features.npy',mmap_mode='r',allow_pickle=False)
    if list(array.shape[:2])!=meta['identity']['shape_prefix'] or array.ndim!=3 or not np.isfinite(array).all():
        raise ValueError('Invalid N x 2 x D feature cache')
    return array,meta

def paired_input(image,raw_sha):
    """Lazy torch imports; fit stage never imports this path or initializes CUDA."""
    import torch
    from ml.agrivision_ml.augmentation import preprocessing
    python_state=random.getstate();numpy_state=np.random.get_state()
    seed=view_seed(raw_sha)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);random.seed(seed);np.random.seed(seed%(2**32))
            clean=preprocessing(320,False,resize='letterbox')(image)
            field=preprocessing(320,True,resize='letterbox',augmentation='field')(image)
            return torch.stack([clean,field])
    finally:random.setstate(python_state);np.random.set_state(numpy_state)

def require_conditions(recipe,conditions,ledger=None):
    if conditions.get('proposal_sha256')!=recipe['proposal_sha256'] or conditions.get('judgment_sha256')!=recipe['judgment_sha256']:
        raise ValueError('Root conditions identities mismatch')
    if not all(conditions.get(f'G{i}') is True for i in range(1,7)):raise ValueError('Root G1-G6 required')
    for crop,c in recipe.get('crops',{}).items():
        scope=conditions.get(crop,{})
        if scope.get('unresolved_cross_boundary_links') or any(
                link not in c['confirmed_links'] for link in scope.get('confirmed_sha_links',[])):
            raise ValueError('Root identity links differ from locked allowlist')
    if ledger is not None:
        if (ledger.get('limit_seconds')!=7200 or ledger.get('active_gpu_track')!='cv_features'
            or ledger.get('proposal_sha256')!=PROPOSAL or ledger.get('judgment_sha256')!=recipe['judgment_sha256']):
            raise ValueError('Shared G5 identity/ownership mismatch')

def validate_lock(recipe):
    if sha(PACKET/'p02-training-proposal.json')!=recipe['proposal_sha256'] or sha(PACKET/'p02-judgment.json')!=recipe['judgment_sha256']:
        raise ValueError('Proposal/judgment changed after plan')
    if sha(ROOT/'ml/agrivision_ml/augmentation.py')!=recipe['augmentation_sha256']:
        raise ValueError('Augmentation implementation changed after plan')
    for crop,c in recipe['crops'].items():
        base=ROOT/f'data/{crop}/prepared'
        for name,key in [('manifest.csv','manifest_sha256'),('labels.json','labels_sha256'),('sources.csv','source_table_sha256')]:
            if sha(base/name)!=c[key]:raise ValueError('Dataset metadata changed after plan')
        for path,digest in c['review_inventory'].items():
            if sha(ROOT/path)!=digest:raise ValueError('Confirmed review snapshot changed')
    for encoder,e in recipe['encoders'].items():
        if sha(e['path'])!=WEIGHTS[encoder][1] or e['sha256']!=WEIGHTS[encoder][1]:raise ValueError('Official pretrained identity changed')

def features(recipe,output,conditions,ledger_path):
    ledger=load(ledger_path);require_conditions(recipe,conditions,ledger)
    budget=min(1800,ledger['reserved_seconds']['cv_features'],7200-ledger['charged_seconds'])
    if budget<=0:raise ValueError('Feature budget exhausted')
    import torch,torchvision
    from PIL import Image,ImageOps
    if not torch.cuda.is_available():raise ValueError('No CUDA; no fallback')
    output.mkdir(parents=True,exist_ok=False);write(output/'recipe-lock.json',recipe)
    start=time.monotonic();timings=[];completed=0
    total=sum(len(c['rows'])*2 for c in recipe['crops'].values())*2
    try:
        for encoder,e in recipe['encoders'].items():
            factory=getattr(torchvision.models,encoder);model=factory(weights=None)
            model.load_state_dict(torch.load(e['path'],map_location='cpu',weights_only=True),strict=True)
            model.classifier[-1]=torch.nn.Identity();model.requires_grad_(False);model.eval().cuda()
            for crop,c in recipe['crops'].items():
                directory=output/crop/encoder;directory.mkdir(parents=True,exist_ok=False)
                chunks=[];input_hash=hashlib.sha256();rows=c['rows']
                # Four originals x two views = physical encoder batch eight.
                for offset in range(0,len(rows),4):
                    if time.monotonic()-start>=budget:raise RuntimeError('G5 feature budget exhausted')
                    before=time.monotonic();batch=[]
                    for row in rows[offset:offset+4]:
                        path=contained(ROOT/f'data/{crop}/prepared/images',row['path'])
                        if sha(path)!=row['sha256']:raise ValueError('Development image SHA changed')
                        with Image.open(path) as im:batch.append(paired_input(ImageOps.exif_transpose(im).convert('RGB'),row['source_sha256']))
                    tensor=torch.stack(batch).flatten(0,1)
                    input_hash.update(tensor.numpy().tobytes())
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                    with torch.inference_mode():encoded=model(tensor.cuda()).cpu().numpy().copy()
                    torch.cuda.synchronize();elapsed=time.monotonic()-before
                    chunks.append(encoded.reshape(len(batch),2,-1));completed+=len(batch)*2
                    measure={'crop':crop,'encoder':encoder,'originals':len(batch),'views':len(batch)*2,
                      'seconds':elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),
                      'peak_reserved':torch.cuda.max_memory_reserved()};timings.append(measure)
                    if offset==0:
                        worst=max(x['seconds']/x['views'] for x in timings)
                        estimate=time.monotonic()-start+worst*(total-completed)*1.25
                        write(directory/'first-batch-feasibility.json',{**measure,'whole_phase_estimate_seconds':estimate,'budget_seconds':budget})
                        if estimate>budget:raise RuntimeError('Whole feature phase estimate exceeds reviewed 1800s; stop')
                arr=np.concatenate(chunks).astype('float32')
                with (directory/'features.npy').open('xb') as f:np.save(f,arr,allow_pickle=False)
                write(directory/'identity.json',{'identity':cache_identity(recipe,crop,encoder),
                  'features_sha256':sha(directory/'features.npy'),'input_tensor_sha256':input_hash.hexdigest(),
                  'libraries':{'torch':torch.__version__,'torchvision':torchvision.__version__},'precision':'fp32 frozen eval'})
            del model;torch.cuda.empty_cache()
        for crop in recipe['crops']:
            a=load(output/crop/'convnext_tiny/identity.json');b=load(output/crop/'convnext_small/identity.json')
            if a['input_tensor_sha256']!=b['input_tensor_sha256']:raise ValueError('Encoder inputs were not paired exactly')
        write(output/'complete.json',{'flags':FLAGS,'completed_views':completed,'timings':timings})
    except BaseException as e:
        write(output/'failure.json',{'error':f'{type(e).__name__}: {e}','flags':FLAGS,'completed_views':completed,'timings':timings});raise
    finally:write(output/'resource-charge.json',{'charged_wall_seconds':time.monotonic()-start,'track':'cv_features','central_ledger_mutated':False})

def report_metrics(y,p,classes,groups):
    from sklearn.metrics import confusion_matrix,f1_score,recall_score
    return {'macro_f1':float(f1_score(y,p,labels=range(classes),average='macro',zero_division=0)),
      'confusion':confusion_matrix(y,p,labels=range(classes)).tolist(),
      'per_class_recall':recall_score(y,p,labels=range(classes),average=None,zero_division=0).tolist(),
      'per_class_count':np.bincount(y,minlength=classes).tolist(),
      'declared_groups':{str(g):{'images':int(sum(groups==g)),
         'accuracy':float(np.mean(y[groups==g]==p[groups==g]))} for g in sorted(set(groups))}}

def fit_one(array,rows,indices,labels,C,views):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    y=np.array([labels.index(rows[i]['label']) for i in indices]);x=np.asarray(array[indices,:views]).reshape(len(indices)*views,-1)
    # lbfgs multinomial for >=3 classes; explicit multi_class where supported.
    import inspect
    kwargs={'C':C,'solver':'lbfgs','penalty':'l2','max_iter':2000,'tol':1e-4,
            'fit_intercept':True,'class_weight':None,'random_state':42}
    if 'multi_class' in inspect.signature(LogisticRegression).parameters:kwargs['multi_class']='multinomial'
    model=LogisticRegression(**kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(x,np.repeat(y,views),sample_weight=loss_weights(rows,indices,views))
    converged=bool(not any(issubclass(w.category,ConvergenceWarning) for w in caught) and max(model.n_iter_)<2000)
    return model,converged,[str(w.message) for w in caught]

def check_execution_code(recipe,stage,conditions,plan_path):
    current=sha(__file__)
    if current==recipe['code_sha256']:return
    amendment=conditions.get('cpu_serialization_amendment',{})
    if (stage!='fit' or amendment.get('cpu_code_sha256')!=current
        or amendment.get('feature_code_sha256')!=recipe['code_sha256']
        or amendment.get('feature_plan_sha256')!=sha(plan_path)):
        raise ValueError('Code changed since recipe lock; reviewed CPU-only amendment required')
    review_path=contained(ROOT,amendment['review_path'])
    if sha(review_path)!=amendment.get('review_sha256'):
        raise ValueError('CPU amendment review identity mismatch')
    review=load(review_path)
    if (review.get('execute_cpu_retry_allowed') is not True
        or review.get('cpu_code_sha256')!=current
        or review.get('feature_plan_sha256')!=sha(plan_path)):
        raise ValueError('CPU-only serialization correction not independently approved')

def fit(recipe,caches,output,conditions):
    """Imports sklearn only; no torch/torchvision import or CUDA API anywhere in this stage."""
    import sklearn
    require_conditions(recipe,conditions)
    if not (caches/'complete.json').is_file() or (caches/'failure.json').exists():
        raise ValueError('CPU fitting requires the completed paired feature phase')
    output.mkdir(parents=True,exist_ok=False)
    write(output/'recipe-lock.json',recipe)
    write(output/'cpu-execution-identity.json',{'cpu_code_sha256':sha(__file__),
      'feature_code_sha256':recipe['code_sha256'],'conditions':conditions,
      'feature_plan_unchanged':True,'feature_cache':str(caches)})
    write(output/'libraries.json',{'sklearn':sklearn.__version__,'numpy':np.__version__,'python':platform.python_version(),'CUDA_initialized':False})
    start=time.monotonic();fit_count=0;summary={}
    with (output/'fits.jsonl').open('x',encoding='utf-8') as log:
        try:
            for crop,c in recipe['crops'].items():
                rows=c['rows'];labels=c['labels'];y=np.array([labels.index(r['label']) for r in rows]);groups=np.array([r['group'] for r in rows]);summary[crop]={}
                paired_hash=None
                for encoder in WEIGHTS:
                    array,meta=verify_cache(recipe,crop,encoder,caches/crop/encoder)
                    if paired_hash is None:paired_hash=meta['input_tensor_sha256']
                    elif paired_hash!=meta['input_tensor_sha256']:raise ValueError('Unpaired feature input tensors')
                    oof=np.full(len(rows),-1);fold_results=[]
                    for fold,f in enumerate(c['folds']):
                        candidates=[]
                        for views in (1,2):
                            for C in (.1,1.,10.):
                                scores=[];ok=True
                                for inner,partition in enumerate(f['inner']):
                                    tr,va=partition['train'],partition['holdout'];assert_partition(rows,tr,va,labels)
                                    before=time.monotonic()
                                    try:
                                        model,converged,warn=fit_one(array,rows,tr,labels,C,views)
                                        predicted=model.predict(array[va,0]);m=report_metrics(y[va],predicted,len(labels),groups[va])
                                        scores.append(m['macro_f1']);ok &= converged
                                        record={'converged':converged,'warnings':warn,'macro_f1':m['macro_f1']}
                                    except Exception as e:ok=False;record={'converged':False,'error':str(e)}
                                    fit_count+=1;record.update(crop=crop,encoder=encoder,fold=fold,inner=inner,C=C,views=views,seconds=time.monotonic()-before)
                                    log.write(json.dumps(record)+'\n');log.flush()
                                candidates.append({'C':C,'views':views,'converged':ok and len(scores)==3,'inner_scores':scores,'mean_macro_f1':float(np.mean(scores)) if len(scores)==3 else -1.})
                        selected=choose(candidates);tr,va=f['outer_train'],f['outer_holdout'];assert_partition(rows,tr,va,labels)
                        model,converged,warn=fit_one(array,rows,tr,labels,selected['C'],selected['views']);fit_count+=1
                        log.write(json.dumps({'crop':crop,'encoder':encoder,'fold':fold,'refit':True,'converged':converged,'warnings':warn})+'\n');log.flush()
                        if not converged:raise RuntimeError('Selected outer refit did not converge')
                        prediction=model.predict(array[va,0]);oof[va]=prediction
                        with (output/f'{crop}-{encoder}-fold{fold}-head.npz').open('xb') as file:
                            np.savez(file,coef=model.coef_,intercept=model.intercept_,classes=model.classes_)
                        fold_results.append({'fold':fold,'selected':selected,'candidates':candidates,
                          'metrics':report_metrics(y[va],prediction,len(labels),groups[va])})
                    if (oof<0).any():raise ValueError('Incomplete OOF coverage')
                    summary[crop][encoder]={'folds':fold_results,'oof':report_metrics(y,oof,len(labels),groups),
                      'oof_predictions':oof.tolist(),'images':len(rows),'declared_groups':len(set(groups))}
                a,b=[summary[crop][e] for e in WEIGHTS]
                summary[crop]['paired_small_minus_tiny']={'fold_macro_f1':[bb['metrics']['macro_f1']-aa['metrics']['macro_f1'] for aa,bb in zip(a['folds'],b['folds'])],
                    'pooled_oof_macro_f1':b['oof']['macro_f1']-a['oof']['macro_f1']}
            if fit_count!=380:raise ValueError('Expected all 380 planned CPU fits')
            write(output/'result.json',{'flags':FLAGS,'crops':summary,'completed_head_fits':fit_count,'planned_head_fits':380,
              'CPU_wall_seconds':time.monotonic()-start,'limitation':'Within-source grouped development; architecture winner score is selection-conditioned, not unbiased field accuracy.'})
        except BaseException as e:
            write(output/'failure.json',{'flags':FLAGS,'error':f'{type(e).__name__}: {e}','completed_head_fits':fit_count,'CPU_wall_seconds':time.monotonic()-start});raise

def protect_output(path):
    p=Path(path).resolve()
    if p.exists():raise FileExistsError(p)
    allowed=(ROOT/'artifacts/experiments/disease_classification').resolve()
    if not p.is_relative_to(allowed) or not p.name.startswith('v2-20261206-'):raise ValueError('New development experiment path required')
    with zipfile.ZipFile(ROOT/'artifacts/history.zip') as z:
        if any(p.name in Path(n).parts for n in z.namelist()):raise FileExistsError('Archived run collision')
    return p

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['plan','features','fit'],default='plan')
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path)
    parser.add_argument('--conditions-file',type=Path);parser.add_argument('--ledger',type=Path);parser.add_argument('--feature-cache',type=Path)
    args=parser.parse_args(argv);conditions=load(args.conditions_file) if args.conditions_file else {}
    if args.stage=='plan':
        if not args.plan.resolve().is_relative_to((ROOT/'docs/local').resolve()):raise ValueError('Plan belongs in docs/local')
        recipe=plan(conditions);args.plan.parent.mkdir(parents=True,exist_ok=True);write(args.plan,recipe)
    else:
        recipe=load(args.plan)
        check_execution_code(recipe,args.stage,conditions,args.plan)
        validate_lock(recipe)
        if not args.output or not args.conditions_file:raise ValueError('Execution requires output and root conditions')
        output=protect_output(args.output)
        if args.stage=='features':
            if not args.ledger:raise ValueError('Features require central G5 ledger')
            features(recipe,output,conditions,args.ledger)
        else:
            if not args.feature_cache:raise ValueError('CPU fitting requires complete feature cache')
            fit(recipe,args.feature_cache,output,conditions)

if __name__=='__main__':main()
