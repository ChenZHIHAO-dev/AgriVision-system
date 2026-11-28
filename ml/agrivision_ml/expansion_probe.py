"""Train a development-only expanded DINOv2 linear head without replacing any active bundle.
Uses shared preprocessing, feature identity checks, grouped manifest validation and metrics.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,random,time,warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from . import linear_probe as probe
from .model import build_model
from .train import read_manifest,_task_metadata
from .experiment_report import save_confusion


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def selected_metrics(truth,predicted,labels):
 score=probe.prediction_metrics(truth,predicted,len(labels));mask=np.array(score['counts'])>0
 score['present_class_macro_f1']=float(np.array(score['f1'])[mask].mean())
 score['present_labels']=[label for label,present in zip(labels,mask)if present]
 return score

def run(args):
 torch.set_num_threads(4);torch.manual_seed(42);random.seed(42);np.random.seed(42)
 args.output.mkdir(parents=True,exist_ok=True)
 config=json.loads(args.labels.read_text(encoding='utf-8'));labels=list(config['labels']);_task_metadata(config)
 rows=read_manifest(args.manifest)
 assert set(r['label']for r in rows)==set(labels)
 identity={'manifest':digest(args.manifest),'labels':digest(args.labels),'weights':digest(args.weights),'method':'frozen_dinov2_linear_head','views':args.views,'input_size':224,'device':args.device,'selection':'C selected by val Macro-F1 only','seed':42}
 plan=args.output/'execution-recipe.json'
 if plan.exists()and json.loads(plan.read_text())!=identity:raise ValueError('Existing experiment identity differs')
 probe.write_json(plan,identity)
 model=build_model('dinov2_vitb14_reg4',len(labels),pretrained=True,input_size=224,pretrained_weights=args.weights).eval().requires_grad_(False)
 model.head=nn.Identity();model.to(args.device)
 cache_args=SimpleNamespace(**vars(args),architecture='dinov2_vitb14_reg4',input_size=224,seed=42,augmentation='light')
 data=probe.feature_cache(cache_args,model,rows,labels)
 best=None;score=-1;search=[]
 for C in [.1,1.,10.]:
  head=LogisticRegression(C=C,class_weight='balanced',max_iter=2000,tol=1e-4)
  with warnings.catch_warnings(record=True)as caught:
   warnings.simplefilter('always',ConvergenceWarning);head.fit(data['train_x'],data['train_y'])
  val=probe.prediction_metrics(data['val_y'],head.predict(data['val_x']),len(labels));converged=not any(issubclass(w.category,ConvergenceWarning)for w in caught)
  search.append({'C':C,'converged':converged,'iterations':head.n_iter_.tolist(),'validation':val});probe.write_json(args.output/'head-search.json',search)
  print(json.dumps({'C':C,'val_accuracy':val['accuracy'],'val_macro_f1':val['macro_f1'],'converged':converged}),flush=True)
  if converged and val['macro_f1']>score:best=head;score=val['macro_f1']
 if best is None:raise RuntimeError('No converged head; no model exported')
 weights,bias=probe.linear_weights(best);model=model.cpu();model.head=nn.Linear(weights.shape[1],len(labels))
 with torch.no_grad():model.head.weight.copy_(torch.from_numpy(weights));model.head.bias.copy_(torch.from_numpy(bias))
 bundle=args.output/'bundle';bundle.mkdir(exist_ok=True);torch.save(model.state_dict(),bundle/'weights.pt')
 report={'method':identity['method'],'active_model_replaced':False,'field_verified':False,'selected_C':best.C,'labels':labels,'internal':{}}
 for split in ['val','test']:
  truth=data[split+'_y'];pred=best.predict(data[split+'_x']);overall=selected_metrics(truth,pred,labels)
  old=truth<14;new=~old
  overall['old14_subset']=selected_metrics(truth[old],pred[old],labels);overall['new2_subset']=selected_metrics(truth[new],pred[new],labels)
  report['internal'][split]=overall
  split_rows=[r for r in rows if r['split']==split]
  with(args.output/f'predictions-{split}.csv').open('w',encoding='utf-8-sig',newline='')as f:
   w=csv.DictWriter(f,fieldnames=['path','true','predicted','correct']);w.writeheader();w.writerows({'path':r['path'],'true':r['label'],'predicted':labels[p],'correct':int(t==p)}for r,t,p in zip(split_rows,truth,pred))
  save_confusion(overall['confusion_matrix'],labels,args.output/f'confusion-{split}.png')
 if args.external_manifest:
  external=read_manifest(args.external_manifest);model.to(args.device);model.head=nn.Identity()
  x,y=probe.encode(model,args.data_root,external,labels,224,batch_size=args.batch_size,device=args.device);pred=best.predict(x)
  report['external']=selected_metrics(y,pred,labels);report['external']['scope']='independent source-labelled market roots and detached leaves; not Henan field validation'
  with(args.output/'predictions-external.csv').open('w',encoding='utf-8-sig',newline='')as f:
   w=csv.DictWriter(f,fieldnames=['path','true','predicted','correct']);w.writeheader();w.writerows({'path':r['path'],'true':r['label'],'predicted':labels[p],'correct':int(t==p)}for r,t,p in zip(external,y,pred))
  save_confusion(report['external']['confusion_matrix'],labels,args.output/'confusion-external.png')
 metadata={'schema_version':1,'task':'crop_identification','architecture':'dinov2_vitb14_reg4','labels':labels,'label_names':config['labels'],'input_size':224,'normalization':'imagenet','resize':'letterbox','augmentation':'light','version':'root-expansion-candidate-20261127','threshold':.98,'margin':.25,'temperature':1.0,'validated':False,'development_only':True,'field_verified':False,'release_stage':'development','manifest_sha256':digest(args.manifest),'weights_sha256':digest(bundle/'weights.pt'),'method':identity['method'],'validation':report['internal']['val'],'training_config':{key:str(value)if isinstance(value,Path)else value for key,value in vars(args).items()},'limitations':'16-class frozen SSL linear-head candidate; source labels and limited new-class observation groups; must not register as a validated field model'}
 probe.write_json(bundle/'metadata.json',metadata);probe.write_json(args.output/'evaluation.json',report)
 print(json.dumps({'bundle':str(bundle),'test_accuracy':report['internal']['test']['accuracy'],'test_macro_f1':report['internal']['test']['macro_f1'],'external_accuracy':report.get('external',{}).get('accuracy'),'field_verified':False}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--external-manifest',type=Path);p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--views',type=int,default=1);run(p.parse_args())
