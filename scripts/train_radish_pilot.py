"""Two frozen-backbone radish pilots, selected and calibrated only on validation groups.

The winner is locked before test or unsupported-mosaic inference. Outputs remain development
only regardless of frame accuracy: there is only one held-out possible-same-leaf group/class.
"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,random,time,warnings,platform
import PIL,sklearn,torchvision
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from ml.agrivision_ml.linear_probe import encode,replace_head,install_head,backbone_digest,prediction_metrics
from ml.agrivision_ml.model import build_model
from ml.agrivision_ml.train import read_manifest

ROOT=Path(__file__).resolve().parents[1]
RECIPE={
 'schema_version':1,'task':'radish_leaf_symptom_classification','seed':42,
 'candidates':[{'architecture':'convnext_tiny','input_size':320},{'architecture':'efficientnet_b0','input_size':224}],
 'method':'frozen_ImageNet_backbone_logistic_regression','epochs':0,
 'training_views':2,'augmentation':'light','resize':'letterbox','normalization':'imagenet',
 'C_values':[.1,1.,10.],'class_weight':'balanced','max_iter':2000,'tol':1e-4,
 'selection':'highest converged validation macro-F1; ties prefer earlier architecture then earlier C; no test read before lock',
 'calibration':{'temperature_grid':[.5,3.,51],'threshold_grid':[.6,.65,.7,.75,.8,.85,.9,.95,.98],'margin_grid':[.05,.1,.12,.15,.2,.25],
  'rule':'maximum val coverage with >=30 accepted and >=98% accepted accuracy; ties accuracy/threshold/margin; fallback .98/.25'},
 'numeric_quality':{'minimum_accuracy':.90,'minimum_macro_f1':.90,'minimum_per_class_recall':.60,'minimum_test_frames_per_class':20,'maximum_unsupported_mosaic_false_accept':.05},
 'release_constraint':'development_only; one conservative test group/class and no independent field source, so production validation cannot pass',
 'unsupported_mosaic':'never train, choose, or calibrate with it; test false-accept once after selected weight/gate lock'
}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def seed(value):torch.manual_seed(value);random.seed(value);np.random.seed(value)
def only_development(rows):
 if any(row['split']not in {'train','val'}for row in rows):raise ValueError('Test data cannot enter feature fitting/search')
 return rows

def validate_cohorts(rows,outside,labels):
 if set(r['label']for r in rows)!=set(labels):raise ValueError('Supported manifest label scope changed')
 for split in ('train','val','test'):
  if set(r['label']for r in rows if r['split']==split)!=set(labels):raise ValueError('A split lacks a supported class')
 if not outside or any(r['label']!='radish_mosaic'or r['split']!='test'for r in outside):raise ValueError('Unsupported symptom cohort scope changed')
 for field in ('path','sha256','group'):
  if{r[field]for r in rows}&{r[field]for r in outside}:raise ValueError('Unsupported '+field+' overlap')

def verify_input_identity(expected,actual):
 for name in ('manifest','labels','sources','review'):
  if expected[name+'_sha256']!=actual[name]:raise ValueError('Frozen '+name+' identity changed')

def choose_candidate(candidates):
 viable=[row for row in candidates if row['converged']]
 if not viable:raise ValueError('No converged candidate')
 return max(viable,key=lambda row:row['validation']['macro_f1'])

def calibrate_logits(logits,truth):
 logits=torch.tensor(logits,dtype=torch.float64);truth=torch.tensor(truth,dtype=torch.long)
 temps=np.linspace(*RECIPE['calibration']['temperature_grid']);losses=[float(torch.nn.functional.cross_entropy(logits/float(t),truth))for t in temps]
 temperature=float(temps[int(np.argmin(losses))]);p=(logits/temperature).softmax(1).numpy();indices=np.argsort(-p,axis=1);top=p[np.arange(len(p)),indices[:,0]];gap=top-p[np.arange(len(p)),indices[:,1]];pred=indices[:,0];choices=[]
 for threshold in RECIPE['calibration']['threshold_grid']:
  for margin in RECIPE['calibration']['margin_grid']:
   keep=(top>=threshold)&(gap>=margin);n=int(keep.sum());acc=float((pred[keep]==truth.numpy()[keep]).mean())if n else 0.
   if n>=30 and acc>=.98:choices.append((n,acc,threshold,margin))
 chosen=max(choices)if choices else(0,0.,.98,.25)
 return {'split':'val','images':len(truth),'temperature':temperature,'threshold':chosen[2],'margin':chosen[3],'accepted_supported':chosen[0],'accepted_accuracy':chosen[1],'coverage':chosen[0]/len(truth),'nll_before':float(torch.nn.functional.cross_entropy(logits,truth)),'nll_after':min(losses),'selection_rule':RECIPE['calibration']['rule']}

def probabilities(logits,calibration):return(torch.tensor(logits,dtype=torch.float64)/calibration['temperature']).softmax(1).numpy()
def accepted(prob,calibration):
 values=np.sort(prob,axis=1);return(values[:,-1]>=calibration['threshold'])&((values[:,-1]-values[:,-2])>=calibration['margin'])

def evaluate_logits(logits,truth,calibration,labels,rows,out,*,unsupported=False):
 prob=probabilities(logits,calibration);pred=prob.argmax(1);keep=accepted(prob,calibration)
 result={'images':len(rows),'groups':len({r['group']for r in rows}),'accepted':int(keep.sum()),'coverage':float(keep.mean())}
 if unsupported:result.update(false_accept_rate=float(keep.mean()),interpretation='Unsupported source-labelled mosaic symptom; every accepted supported label is an unsupported-symptom misaccept, never healthy ground truth.')
 else:
  result.update(prediction_metrics(np.asarray(truth),pred,len(labels)));result['selective_accuracy']=float((pred[keep]==np.asarray(truth)[keep]).mean())if keep.any()else None
 with out.open('w',encoding='utf-8-sig',newline='')as stream:
  fields=['path','sha256','group','true_label','predicted_label','accepted','top_score','margin','raw_logits','probabilities'];writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
  for row,raw,scores,index,allow in zip(rows,logits,prob,pred,keep):
   ordered=np.sort(scores);writer.writerow({'path':row['path'],'sha256':row['sha256'],'group':row['group'],'true_label':row['label'],'predicted_label':labels[index],'accepted':bool(allow),'top_score':float(ordered[-1]),'margin':float(ordered[-1]-ordered[-2]),'raw_logits':json.dumps(raw.tolist()),'probabilities':json.dumps(scores.tolist())})
 return result

def run(args):
 torch.set_num_threads(4);seed(RECIPE['seed']);args.output.mkdir(parents=True,exist_ok=True)
 if(args.output/'recipe-lock.json').exists():raise FileExistsError('A locked experiment already exists; resume is not implicit')
 config=json.loads(args.labels.read_text(encoding='utf8'));labels=list(config['labels']);rows=read_manifest(args.manifest);outside=read_manifest(args.unsupported)
 if len(labels)!=4 or 'radish_mosaic'in labels:raise ValueError('Four-class supported scope required')
 validate_cohorts(rows,outside,labels)
 source_report=json.loads(args.manifest.with_name('manifest.report.json').read_text(encoding='utf8'))
 identities={'manifest':sha(args.manifest),'labels':sha(args.labels),'unsupported_mosaic':sha(args.unsupported),'review':sha(ROOT/'data/radish/review/visual-groups.json'),'sources':sha(args.manifest.with_name('sources.csv'))}
 verify_input_identity(source_report,identities)
 code={str(p.relative_to(ROOT)).replace('\\','/'):sha(p)for p in[Path(__file__),ROOT/'ml/agrivision_ml/linear_probe.py',ROOT/'ml/agrivision_ml/model.py',ROOT/'ml/agrivision_ml/train.py',ROOT/'ml/agrivision_ml/augmentation.py']}
 environment={'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'sklearn':sklearn.__version__,'numpy':np.__version__,'pillow':PIL.__version__,'device':args.device,'threads':4,'batch_size':args.batch_size}
 write(args.output/'recipe-lock.json',{'recipe':RECIPE,'inputs':identities,'code':code,'environment':environment,'created_utc':datetime.now(timezone.utc).isoformat(),'predictions_consulted':False})
 dev=only_development([r for r in rows if r['split']in{'train','val'}]);candidates=[];models={};started=time.time()
 for spec in RECIPE['candidates']:
  architecture=spec['architecture'];size=spec['input_size'];seed(42);print('BACKBONE',architecture,flush=True)
  model=build_model(architecture,len(labels),pretrained=True).eval().requires_grad_(False);replace_head(model,architecture,nn.Identity());digest=backbone_digest(model);model.to(args.device)
  train=[r for r in dev if r['split']=='train'];val=[r for r in dev if r['split']=='val']
  x,y=encode(model,ROOT,train,labels,size,batch_size=args.batch_size,device=args.device)
  seed(42);ax,ay=encode(model,ROOT,train,labels,size,training=True,batch_size=args.batch_size,device=args.device)
  vx,vy=encode(model,ROOT,val,labels,size,batch_size=args.batch_size,device=args.device)
  x,y=np.concatenate([x,ax]),np.concatenate([y,ay]);np.savez_compressed(args.output/(architecture+'-development-features.npz'),train_x=x,train_y=y,val_x=vx,val_y=vy)
  for C in RECIPE['C_values']:
   clf=LogisticRegression(C=C,class_weight='balanced',max_iter=RECIPE['max_iter'],tol=RECIPE['tol'])
   with warnings.catch_warnings(record=True)as caught:
    warnings.simplefilter('always',ConvergenceWarning);clf.fit(x,y)
   converged=not any(issubclass(item.category,ConvergenceWarning)for item in caught)
   validation=prediction_metrics(vy,clf.predict(vx),len(labels));entry={'architecture':architecture,'input_size':size,'C':C,'converged':converged,'iterations':clf.n_iter_.tolist(),'validation':validation,'backbone_sha256':digest};candidates.append(entry)
   models[(architecture,C)]=(clf,vx,vy)
   write(args.output/'validation-search.json',candidates);print(json.dumps(entry),flush=True)
  del model,x,y,ax,ay,vx,vy;gc.collect();torch.cuda.empty_cache()
 selected=choose_candidate(candidates);clf,vx,vy=models[(selected['architecture'],selected['C'])];calibration=calibrate_logits(clf.decision_function(vx),vy)
 bundle=args.output/'bundle';bundle.mkdir();architecture=selected['architecture'];size=selected['input_size'];seed(42)
 model=build_model(architecture,len(labels),pretrained=True).eval().requires_grad_(False);replace_head(model,architecture,nn.Identity());assert backbone_digest(model)==selected['backbone_sha256'];install_head(model,architecture,clf,len(labels));torch.save(model.state_dict(),bundle/'weights.pt')
 metadata={'schema_version':1,'crop':'radish','architecture':architecture,'labels':labels,'label_names':config['labels'],'input_size':size,'normalization':'imagenet','resize':'letterbox','augmentation':'light','version':'radish-4class-frozen-'+datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S'),'threshold':calibration['threshold'],'margin':calibration['margin'],'temperature':calibration['temperature'],'calibration':calibration,'validated':False,'development_only':True,'field_verified':False,'release_stage':'development','method':RECIPE['method'],'manifest_sha256':identities['manifest'],'training_config':{**RECIPE,'data_root':str(ROOT),'manifest':str(args.manifest),'labels':str(args.labels)},'environment':environment,'validation':selected['validation'],'scope':config['scope'],'source_limitations':source_report['limitations'],'weights_sha256':sha(bundle/'weights.pt')}
 write(bundle/'metadata.json',metadata);write(bundle/'calibration.json',calibration)
 selection_lock={'selected_candidate':selected,'calibration':calibration,'weights_sha256':sha(bundle/'weights.pt'),'metadata_sha256':sha(bundle/'metadata.json'),'inputs':identities,'test_or_mosaic_predictions_consulted':False};write(args.output/'selection-before-test-lock.json',selection_lock)
 print('SELECTION_AND_CALIBRATION_LOCKED',architecture,clf.C,flush=True)
 # Only the locked winner sees held-out images. No subsequent change to fitted head or thresholds.
 replace_head(model,architecture,nn.Identity());model.to(args.device);testing=[r for r in rows if r['split']=='test']
 tx,ty=encode(model,ROOT,testing,labels,size,batch_size=args.batch_size,device=args.device);test=evaluate_logits(clf.decision_function(tx),ty,calibration,labels,testing,args.output/'test-predictions.csv')
 # Unknown mosaic has no supported label index; the decoder receives a read-only placeholder only.
 mapped=[{**r,'label':labels[0]}for r in outside];ux,_=encode(model,ROOT,mapped,labels,size,batch_size=args.batch_size,device=args.device);unknown=evaluate_logits(clf.decision_function(ux),None,calibration,labels,outside,args.output/'unsupported-mosaic-predictions.csv',unsupported=True)
 requirements=RECIPE['numeric_quality'];numeric=test['accuracy']>=requirements['minimum_accuracy']and test['macro_f1']>=requirements['minimum_macro_f1']and min(test['recall'])>=requirements['minimum_per_class_recall']and min(test['counts'])>=requirements['minimum_test_frames_per_class']and unknown['false_accept_rate']<=requirements['maximum_unsupported_mosaic_false_accept']
 result={'selected':selected,'calibration':calibration,'test':test,'unsupported_mosaic':unknown,'numeric_gate_pass':numeric,'production_validation_pass':False,'production_blockers':['Only one held-out possible-same-leaf group/class; no author leaf IDs or independent field source.']+([]if numeric else['Predeclared numerical quality gate failed; no threshold changes on test/mosaic.']),'elapsed_seconds':time.time()-started,'inputs':identities,'bundle':bundle.as_posix(),'weights_sha256':sha(bundle/'weights.pt')}
 write(args.output/'result.json',result);print(json.dumps(result,ensure_ascii=True),flush=True);del model;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,default=ROOT/'data/radish/prepared/manifest.csv');parser.add_argument('--labels',type=Path,default=ROOT/'data/radish/prepared/labels.json');parser.add_argument('--unsupported',type=Path,default=ROOT/'data/radish/prepared/unsupported-mosaic.csv');parser.add_argument('--output',type=Path,required=True);parser.add_argument('--device',default='cuda');parser.add_argument('--batch-size',type=int,default=16);run(parser.parse_args())
