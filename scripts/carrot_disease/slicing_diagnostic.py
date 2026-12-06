"""p02-d fixed validation diagnostic. Default audits annotations; never reads test pixels."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PREP = ROOT/'data/carrot/optima-detection/prepared'
BUNDLE = ROOT/'artifacts/experiments/carrot-disease/lr-earlystop-v2-20261130b'
RUN = ROOT/'artifacts/experiments/carrot-disease/v2-20261206-slicing'
PACKET = ROOT/'docs/local/v2-2026-12-06-iteration'
EXPECTED = {'manifest.json': '8f74cc578e15d76e0cd56d46c288b4a0c7d7f0454ed4cf4579575b0931c009f6',
 'coco-train.json': 'f8e4685d60ac2e9c936259e17dbb7174d66e1922891d9ac9bb10d2950ef1e305',
 'coco-val.json': '616c4b77ce6def4ba4fc5b159eed59ea6ebfca42c5de61e79731db23d552844d'}
WEIGHT_SHA = '37ac9a84ec5411f1bfa36d13ffb490407dba57da2e3e8b964f1ed14e2ff56ec3'
PROPOSAL_SHA = '225a63ae7f9d0de6095c164db047ed133f2a6e4b4460cc871c141278db50b0e2'
FLAGS = {'development_only': True, 'validated': False, 'field_verified': False,
         'development_ready': False, 'internal_acceptance_passed': False}
SETTINGS = {'tile':512,'stride':384,'score_floor':.001,'internal_nms':.5,
            'global_class_aware_nms':.5,'box_cap':100,'min_size':960,'max_size':1280,
            'rpn_pre_nms_top_n_test':1000,'rpn_post_nms_top_n_test':1000,
            'rpn_nms_thresh':.7,'rpn_score_thresh':0., 'operating_score':.50}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_new(path, value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def image_path(row, root=ROOT/'data'):
    p=(root/row['path']).resolve()
    if not p.is_relative_to(root.resolve()) or row['split'] not in ('train','val'):
        raise ValueError('Image not in development allowlist/root')
    return p

def audit_annotations(coco):
    images={r['id']:r for r in coco['images']}
    categories={r['id'] for r in coco['categories']}
    if len(images)!=len(coco['images']) or categories!={1}:
        raise ValueError('Duplicate image IDs or category contract mismatch')
    seen=set();sizes=Counter()
    for a in coco['annotations']:
        if a['id'] in seen or a['image_id'] not in images or a['category_id'] not in categories:
            raise ValueError('Annotation ID/image/category mismatch')
        seen.add(a['id']);x,y,w,h=a['bbox'];im=images[a['image_id']]
        if (not all(math.isfinite(float(v)) for v in (x,y,w,h,a['area']))
            or w<=0 or h<=0 or x < -1e-5 or y < -1e-5
            or x+w>im['width']+1e-5 or y+h>im['height']+1e-5
            or not math.isclose(a['area'],w*h,rel_tol=1e-8,abs_tol=1e-5)
            or a.get('iscrowd',0)!=0):
            raise ValueError('Invalid annotation bounds/area/crowd')
        sizes['small' if a['area']<32**2 else 'medium' if a['area']<96**2 else 'large']+=1
    return {'images':len(images),'boxes':len(seen),'original_pixel_area_counts':dict(sizes),
            'bounds_area_category_ids_valid':True}

def overlay_ids(coco):
    ids=sorted(i['id'] for i in coco['images'])
    chosen=[ids[0],ids[len(ids)//2],ids[-1]]
    distinct=[]
    for a in sorted(coco['annotations'],key=lambda a:(a['area'],a['image_id'],a['id'])):
        if a['image_id'] not in distinct:
            distinct.append(a['image_id'])
        if len(distinct)==5:break
    return list(dict.fromkeys(chosen+distinct))

def exclusion_audit(rows, confirmed_links=()):
    """Metadata-only transitive SHA/group/confirmed-link exclusion, never final file reads."""
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):parent[find(a)]=find(b)
    for r in rows:union('s:'+r['sha256'],'g:'+r['group_id'])
    for a,b in confirmed_links:union('s:'+a,'s:'+b)
    final={find('s:'+r['sha256']) for r in rows if r['split']=='test'}
    bad=[r['id'] for r in rows if r['split'] in ('train','val') and find('s:'+r['sha256']) in final]
    if bad:raise ValueError(f'Final-linked development component: {bad}')
    train={find('s:'+r['sha256']) for r in rows if r['split']=='train'}
    if any(find('s:'+r['sha256']) in train for r in rows if r['split']=='val'):
        raise ValueError('Train/validation confirmed-component overlap')
    return {'final_metadata_rows':sum(r['split']=='test' for r in rows),
            'final_pixels_read':0,'confirmed_sha_links':list(confirmed_links),
            'capture_independence':'unverified individual plants and sequential-frame dependence'}

def starts(length, tile=512, stride=384):
    if length<=0:raise ValueError('Invalid image side')
    if length<=tile:return [0]
    return sorted(set(list(range(0,length-tile+1,stride))+[length-tile]))

def tile_windows(width,height):
    return [(x,y,min(x+512,width),min(y+512,height)) for y in starts(height) for x in starts(width)]

def restore(box, offset, width, height):
    x,y=offset
    values=[box[0]+x,box[1]+y,box[2]+x,box[3]+y]
    if not all(math.isfinite(float(v)) for v in values):return None
    values=[max(0.,min(float(v),float(limit))) for v,limit in zip(values,(width,height,width,height))]
    return values if values[2]>values[0] and values[3]>values[1] else None

def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)

def class_nms(boxes,scores,labels,threshold=.5,cap=100):
    keep=[]
    for i in sorted(range(len(scores)),key=lambda i:(-scores[i],i)):
        if not any(labels[i]==labels[k] and overlap(boxes[i],boxes[k])>threshold for k in keep):
            keep.append(i)
            if len(keep)==cap:break
    return keep

def preflight(confirmed_links=()):
    for name,expected in EXPECTED.items():
        if sha(PREP/name)!=expected:raise ValueError(f'Input identity changed: {name}')
    if sha(BUNDLE/'weights.pt')!=WEIGHT_SHA:raise ValueError('Checkpoint identity changed')
    if sha(PACKET/'p02-training-proposal.json')!=PROPOSAL_SHA:raise ValueError('Proposal identity changed')
    rows=load(PREP/'manifest.json');val=sorted([r for r in rows if r['split']=='val'],key=lambda r:r['id'])
    if Counter(r['split'] for r in rows)!=Counter(train=291,val=197,test=151):
        raise ValueError('Fixed split support changed')
    exclusion=exclusion_audit(rows,confirmed_links)
    audits={}
    for split in ('train','val'):
        coco=load(PREP/f'coco-{split}.json');audits[split]=audit_annotations(coco)
        selected={r['id']:r for r in rows if r['split']==split}
        if set(selected)!={r['id'] for r in coco['images']}:raise ValueError('Manifest/COCO image IDs differ')
        for im in coco['images']:
            r=selected[im['id']]
            if (im['file_name'],im['width'],im['height'])!=(r['path'],r['width'],r['height']):
                raise ValueError('Manifest/COCO path/dimensions differ')
            boxes=[[a['bbox'][0],a['bbox'][1],sum(a['bbox'][::2]),sum(a['bbox'][1::2])]
                   for a in coco['annotations'] if a['image_id']==r['id']]
            if len(boxes)!=len(r['boxes_xyxy']) or any(abs(a-b)>1e-5 for x,y in zip(boxes,r['boxes_xyxy']) for a,b in zip(x,y)):
                raise ValueError('Manifest/COCO boxes differ')
            if sha(image_path(r))!=r['sha256']:raise ValueError('Development image SHA changed')
    return rows,val,{'annotation_audit':audits,'exclusion':exclusion,
       'overlays_predetermined_ids':overlay_ids(load(PREP/'coco-val.json')),
       'allowlist_val':[{'id':r['id'],'path':r['path'],'sha256':r['sha256']} for r in val],
       'weights_sha256':WEIGHT_SHA,'input_sha256':EXPECTED,'proposal_sha256':PROPOSAL_SHA,
       'judgment_sha256':sha(PACKET/'p02-judgment.json'),'code_sha256':sha(__file__),
       'code_files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (
          Path(__file__),ROOT/'ml/agrivision_ml/detection.py',
          ROOT/'scripts/carrot_disease/detection_metrics.py')},
       'source_metadata_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (
          ROOT/'data/carrot/sources/optima/zip-index.json',
          ROOT/'data/carrot/sources/optima/extraction-receipts.json',
          ROOT/'data/carrot/sources/audit/optima-6778646.json') if p.exists()},
       'settings':SETTINGS,'flags':FLAGS,'python':platform.python_version()}

def overlays(val, report, output):
    from PIL import Image,ImageDraw
    output.mkdir(parents=True,exist_ok=False)
    chosen=report['overlays_predetermined_ids'];mapping=[]
    for r in val:
        if r['id'] not in chosen:continue
        with Image.open(image_path(r)) as im:
            if im.size!=(r['width'],r['height']):raise ValueError('Original pixel size mismatch')
            im=im.convert('RGB');draw=ImageDraw.Draw(im)
            for n,b in enumerate(r['boxes_xyxy']):
                draw.rectangle(b,outline='#ff3030',width=3);draw.text((b[0],b[1]),str(n),fill='white')
            p=output/f"val-{r['id']}.jpg";im.save(p,quality=95)
            mapping.append({'id':r['id'],'path':r['path'],'raw_sha256':r['sha256'],
                'overlay':str(p),'overlay_sha256':sha(p),'boxes':r['boxes_xyxy']})
    write_new(output/'index.json',mapping)
    return mapping

def check_execution(conditions, ledger, report):
    if conditions.get('judgment_sha256')!=report['judgment_sha256'] or conditions.get('proposal_sha256')!=PROPOSAL_SHA:
        raise ValueError('Conditions identities mismatch')
    if not all(conditions.get(k) is True for k in ['G1','G2','G3','G4','G5','G6','annotation_alignment_approved']):
        raise ValueError('Explicit root conditions/alignment approval required')
    if conditions.get('unresolved_cross_boundary_links'):
        raise ValueError('Unresolved cross-boundary links require independent review')
    if ledger.get('proposal_sha256')!=PROPOSAL_SHA or ledger.get('judgment_sha256')!=report['judgment_sha256']:
        raise ValueError('G5 ledger identity mismatch')
    if ledger.get('limit_seconds')!=7200 or not 0<=ledger.get('charged_seconds',-1)<7200:
        raise ValueError('G5 ledger budget invalid/exhausted')
    if ledger.get('active_gpu_track')!='carrot':raise ValueError('Root must grant sole carrot GPU ownership')
    available=min(7200-ledger['charged_seconds'],ledger.get('reserved_seconds',{}).get('carrot',0))
    if not 0<conditions.get('estimated_paired_seconds',0)<=available:
        raise ValueError('Complete paired estimate exceeds shared G5 budget')

def metrics(coco_path,predictions,rows):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from scripts.carrot_disease.detection_metrics import operating_point
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO(str(coco_path));items=[]
        for p in predictions:
            for b,s,c in zip(p['boxes'],p['scores'],p['labels']):
                items.append({'image_id':p['image_id'],'category_id':c,
                              'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'score':s})
        if items:dt=gt.loadRes(items)
        else:
            dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
        e=COCOeval(gt,dt,'bbox');e.params.imgIds=[r['id'] for r in rows];e.params.maxDets=[1,10,100]
        e.evaluate();e.accumulate();e.summarize()
    names=['AP50_95','AP50','AP75','AP_S','AP_M','AP_L','AR1','AR10','AR100','AR_S','AR_M','AR_L']
    return {'coco':{name:None if value<0 else float(value) for name,value in zip(names,e.stats)},
            'maxDets':[1,10,100],'model_output_cap':100,'fixed_score_050':operating_point(rows,predictions,.50),
            'unmatched_interpretation':'Annotation-relative unmatched boxes; no healthy specificity or pathogen diagnosis.'}

def execute(val,report,conditions,ledger_path):
    ledger=load(ledger_path);check_execution(conditions,ledger,report)
    if RUN.exists():raise ValueError('Experiment already exists')
    history=ROOT/'artifacts/history.zip'
    if history.exists():
        with zipfile.ZipFile(history) as z:
            if any('carrot-disease/v2-20261206-slicing/' in n for n in z.namelist()):raise ValueError('Historical run collision')
    import torch,torchvision
    from torchvision.transforms.functional import to_tensor
    from ml.agrivision_ml.detection import build_detector
    if not torch.cuda.is_available():raise ValueError('No CUDA; return scope for review instead of fallback')
    RUN.mkdir(parents=True,exist_ok=False)
    metadata=load(BUNDLE/'metadata.json');metadata['threshold']=.001
    metadata['detector'].update(min_size=960,max_size=1280,max_detections=100,nms_iou_threshold=.5)
    report.update(libraries={'torch':torch.__version__,'torchvision':torchvision.__version__},
                  conditions=conditions,ledger_before=ledger)
    write_new(RUN/'recipe-lock.json',report)
    predictions={'full':[],'tiles':[]};costs=[];started=time.monotonic();last=started
    available=min(7200-ledger['charged_seconds'],ledger['reserved_seconds']['carrot'])
    from PIL import Image
    try:
        model=build_detector(metadata);model.load_state_dict(torch.load(BUNDLE/'weights.pt',map_location='cpu',weights_only=True),strict=True)
        model.eval().cuda();model.rpn._pre_nms_top_n['testing']=1000;model.rpn._post_nms_top_n['testing']=1000
        model.rpn.nms_thresh=.7;model.rpn.score_thresh=0.
        for index,r in enumerate(val):
            if time.monotonic()-started>=available:raise RuntimeError('G5 remaining budget exhausted')
            with Image.open(image_path(r)) as source:
                image=source.convert('RGB');w,h=image.size
                for arm in ('full','tiles'):
                    boxes=[];scores=[];labels=[];truncated=0
                    windows=[(0,0,w,h)] if arm=='full' else tile_windows(w,h)
                    for x,y,x2,y2 in windows:
                        if time.monotonic()-started>=available:raise RuntimeError('G5 remaining budget exhausted')
                        with torch.inference_mode():
                            output=model([to_tensor(image.crop((x,y,x2,y2))).cuda()])[0]
                        for box,score,label in zip(output['boxes'].cpu().tolist(),output['scores'].cpu().tolist(),output['labels'].cpu().tolist()):
                            if score<.001:continue
                            if label!=1:raise ValueError('Unexpected foreground class')
                            truncated+=int(arm=='tiles' and (box[0]<=1 or box[1]<=1 or box[2]>=x2-x-1 or box[3]>=y2-y-1))
                            restored=restore(box,(x,y),w,h)
                            if restored is not None:boxes.append(restored);scores.append(score);labels.append(label)
                    keep=class_nms(boxes,scores,labels)
                    predictions[arm].append({'image_id':r['id'],'boxes':[boxes[k] for k in keep],
                        'scores':[scores[k] for k in keep],'labels':[labels[k] for k in keep],
                        'passes':len(windows),'tile_border_detections_before_nms':truncated})
            torch.cuda.synchronize();now=time.monotonic();costs.append(now-last);last=now
            if index==0 and max(costs)*len(val)*1.25>available:
                raise RuntimeError('Measured paired completion estimate exceeds G5; return for review')
        # All predictions fixed and hashed before any metric computation.
        hashes={}
        for arm,p in predictions.items():
            file=RUN/f'predictions-{arm}.json';write_new(file,p);hashes[arm]=sha(file)
        write_new(RUN/'prediction-identities.json',hashes)
        result={'flags':FLAGS,'prediction_sha256':hashes,'paired_frame_seconds':costs,
                'wall_seconds':time.monotonic()-started,'metrics':{a:metrics(PREP/'coco-val.json',p,val) for a,p in predictions.items()}}
        write_new(RUN/'result.json',result)
    except BaseException as e:
        write_new(RUN/'failure.json',{'flags':FLAGS,'error':f'{type(e).__name__}: {e}',
            'completed_pairs':min(map(len,predictions.values())),'wall_seconds':time.monotonic()-started})
        for arm,p in predictions.items():write_new(RUN/f'partial-{arm}.json',p)
        raise
    finally:
        write_new(RUN/'resource-charge.json',{'charged_wall_seconds':time.monotonic()-started,
          'ledger_sha256_at_start':sha(ledger_path),'track':'carrot',
          'charge_policy':'Conservative process wall including IO/metrics; root settles central ledger',
          'limits_checked_before_each_model_pass':True})

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--overlays',type=Path);p.add_argument('--execute',action='store_true')
    p.add_argument('--conditions-file',type=Path);p.add_argument('--ledger',type=Path)
    args=p.parse_args(argv)
    for target in (args.report,args.overlays):
        if target is not None and (not target.resolve().is_relative_to((ROOT/'docs/local').resolve()) or target.exists()):
            raise ValueError('Reports/overlays require new paths under docs/local')
    conditions=load(args.conditions_file) if args.conditions_file else {}
    _,val,report=preflight(conditions.get('confirmed_sha_links',[]))
    if args.overlays:report['overlays']=overlays(val,report,args.overlays)
    args.report.parent.mkdir(parents=True,exist_ok=True);write_new(args.report,report)
    if args.execute:
        if not args.conditions_file or not args.ledger:raise ValueError('--execute requires root conditions and G5 ledger')
        execute(val,report,conditions,args.ledger)
    print(json.dumps({'report':str(args.report),'validation_images':len(val),'gpu_inference':args.execute}))

if __name__=='__main__':main()
