"""Evaluate a fixed expansion candidate on newly collected licensed sources, without fitting it.
Only source groups/images free of near-duplicate links to the candidate's manifest are scored.
"""
from __future__ import annotations
import argparse,csv,json
from collections import Counter
from pathlib import Path
import torch
from .inference import Predictor
from .linear_probe import encode
from .expansion_probe import selected_metrics
from .train import read_manifest
from .preprocessing.images import fingerprint
from .preprocessing.groups import group_duplicate_photos
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/crop-identification/expansion'

def evaluate(args):
 torch.set_num_threads(4)
 model=Predictor(args.bundle,args.device)
 frozen=[]
 for row in read_manifest(BASE/'prepared/manifest.csv'):
  path=ROOT/'data'/row['path'];sha,dhash=fingerprint(path)
  if sha!=row['sha256']:raise ValueError('Candidate source image differs from frozen manifest')
  frozen.append({**row,'path':path.relative_to(ROOT).as_posix(),'dhash':dhash,'candidate_internal':True})
 sources=[]
 collection=json.loads((BASE/'review/collection.json').read_text(encoding='utf-8'))
 sources.extend(row for row in collection['images']if row['source']=='mendeley-42class-v2')
 bangla=BASE/'sources/banglaveg-v4/inventory.json'
 if bangla.exists():
  sources.extend({**row,'label':'radish'}for row in json.loads(bangla.read_text(encoding='utf-8'))['images']if row['source_label'].casefold()=='radish')
 rows=[];lookup={};invalid=[]
 for source in sources:
  try:sha,dhash=fingerprint(ROOT/source['path'])
  except Exception as exc:invalid.append({'id':source['id'],'error':type(exc).__name__});continue
  row={'path':Path(source['path']).as_posix(),'label':source['label'],'group':source['group'],'sha256':sha,'dhash':dhash,'split':'test'}
  rows.append(row);lookup[row['path']]=source
 safe=[];held=[]
 for cluster in group_duplicate_photos(frozen+rows):
  new=[row for row in cluster if not row.get('candidate_internal')]
  if any(row.get('candidate_internal')for row in cluster) or len({row['label']for row in cluster})>1:
   held.extend({'path':row['path'],'reason':'near/exact duplicate links candidate internal data or conflicting source labels'}for row in new)
  else:safe.extend(new)
 seen=set();unique=[];exact_duplicates=[]
 for row in safe:
  if row['sha256']in seen:exact_duplicates.append(row['path']);continue
  seen.add(row['sha256']);unique.append(row)
 safe=unique
 args.output.mkdir(parents=True,exist_ok=True)
 fields=['path','label','group','sha256','split']
 with(args.output/'manifest.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(safe)
 if not safe:raise ValueError('No independent source images available')
 x,y=encode(model.model,ROOT,safe,model.labels,model.metadata['input_size'],batch_size=args.batch_size,device=args.device)
 predicted=x.argmax(axis=1)
 result={'candidate_bundle':str(args.bundle),'model_weights_sha256':model.metadata['weights_sha256'],'no_model_fitting':True,'source_label_evaluation':True,'field_verified':False,'images':len(safe),'counts':dict(Counter(lookup[r['path']]['source']for r in safe)),'overall':selected_metrics(y,predicted,model.labels),'sources':{},'held':held,'external_exact_duplicates':exact_duplicates,'invalid':invalid,'limitation':'market-root source batches are not independent photographed crops; no Henan field or cultivar-level validation; candidate parameters remain unchanged'}
 for source in sorted({lookup[r['path']]['source']for r in safe}):
  mask=[lookup[r['path']]['source']==source for r in safe]
  result['sources'][source]=selected_metrics(y[mask],predicted[mask],model.labels)
 with(args.output/'predictions.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=['path','source','true','predicted','correct']);w.writeheader();w.writerows({'path':r['path'],'source':lookup[r['path']]['source'],'true':r['label'],'predicted':model.labels[p],'correct':int(t==p)}for r,t,p in zip(safe,y,predicted))
 (args.output/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'images':len(safe),'accuracy':result['overall']['accuracy'],'by_source':{s:v['accuracy']for s,v in result['sources'].items()},'held':len(held),'field_verified':False}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=16);evaluate(p.parse_args())
