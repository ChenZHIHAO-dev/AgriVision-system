"""Retain current16 crop identity while learning author-labelled leaf views.
Train/val only. Frozen regression and independently collected challenge are separate reporting.
"""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,math,random,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,WeightedRandomSampler
from ml.agrivision_ml.model import build_model
from ml.agrivision_ml.train import Images,read_manifest,metrics
from ml.agrivision_ml.linear_probe import encode,validate_source_images
from scripts.train_radish_pilot import calibrate_logits
ROOT=Path(__file__).resolve().parents[2];DATA=ROOT/'data/crop-identification/leaf-expansion/prepared';TEACHER=ROOT/'artifacts/experiments/crop-expansion/round2/internal-preview'
PLAN={'seed':42,'architecture':'dinov2_vitb14_reg4','input_size':224,'resize':'letterbox','augmentation':'light','train_views':2,'sampler':'equal16class -> equal replay/new_leaf pool where available -> source -> conservative group -> frame','head':{'anchor_values':[.1,1.,10.],'lr':3e-4,'epochs':40,'patience':6,'draws':6000,'batch_size':256,'KD_weight':.5,'KD_temperature':2.,'anchor_normalization':'sum(weight/bias squared delta) / 16'},'tail':{'unfreeze':'last2 blocks + final norm + head only','lr':1e-6,'head_lr':1e-5,'epochs':6,'patience':2,'draws':6000,'batch_size':8,'KD_weight':.5,'KD_temperature':2.},'validation':'eligible if replay accuracy and macroF1 within .005 of unchanged current16, then maximize mean(replay macroF1, new_leaf present-class macroF1); baseline included; never test for selection','calibration':'winner only, val temperature NLL and maximum coverage at >=98% accepted accuracy and >=30 accepted, same fixed grid as existing pipeline','promotion':{'old779_accuracy_and_macroF1_no_drop':True,'root82_accuracy_and_presentF1_no_drop':True,'old_per_class_recall_max_drop':.05,'leaf_images_per_reported_class':20,'leaf_accuracy':.90,'leaf_present_macroF1':.90,'leaf_min_recall':.80,'leaf_accepted_accuracy':.95,'independent_source_held_out':True,'ten_groups_per_class':'stronger generalization evidence, not internal-preview requirement; actual groups always disclosed','leaf_vs_rosette_context':'separate; never combine to meet leaf-only count','field_verified':False},'final':'root separately freezes challenge before inference; all baselines and candidates fixed before single report; no prediction-based edits'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def csv_rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def seed(v=42):random.seed(v);np.random.seed(v);torch.manual_seed(v)
def scored(truth,logits,classes=16):
 pred=np.asarray(logits).argmax(1);matrix=np.zeros((classes,classes),dtype=np.int64);np.add.at(matrix,(np.asarray(truth),pred),1);r=metrics(matrix);present=np.array(r['counts'])>0;r['present_class_macro_f1']=float(np.array(r['f1'])[present].mean());return r

def sampling_weights(rows):
 hierarchy=defaultdict(lambda:defaultdict(lambda:defaultdict(set)));counts=Counter()
 for r in rows:
  source=r.get('source')or'unknown';key=(r['label'],r['pool'],source,r['group']);hierarchy[key[0]][key[1]][source].add(key[3]);counts[key]+=1
 weights=[]
 for r in rows:
  label,pool,source,group=r['label'],r['pool'],r.get('source')or'unknown',r['group'];weights.append(1/(len(hierarchy[label])*len(hierarchy[label][pool])*len(hierarchy[label][pool][source])*counts[label,pool,source,group]))
 return torch.tensor(weights,dtype=torch.double)

def retention_kd(logits,reference,replay_mask,T=2.):
 # The teacher and student both have16 columns. Never pad14 or use target<14.
 if logits.shape[1]!=16 or reference.shape[1]!=16:raise ValueError('Full16 distillation required')
 if not replay_mask.any():return logits.sum()*0
 return F.kl_div(F.log_softmax(logits[replay_mask].float()/T,dim=1),F.softmax(reference[replay_mask].float()/T,dim=1),reduction='batchmean')*T*T

def val_summary(truth,logits,rows,baseline=None):
 masks={name:np.array([r['pool']==name for r in rows])for name in ['replay','new_leaf']};report={name:scored(truth[mask],logits[mask])for name,mask in masks.items()};report['score']=(report['replay']['macro_f1']+report['new_leaf']['present_class_macro_f1'])/2
 report['retention_eligible']=baseline is None or(report['replay']['accuracy']>=baseline['replay']['accuracy']-.005 and report['replay']['macro_f1']>=baseline['replay']['macro_f1']-.005)
 return report

def load_model(device='cpu'):
 meta=json.loads((TEACHER/'metadata.json').read_text(encoding='utf8'));model=build_model(meta['architecture'],16,input_size=meta['input_size']);model.load_state_dict(torch.load(TEACHER/'weights.pt',map_location='cpu',weights_only=True));return model.to(device).eval(),meta

def inputs():
 source={r['path']:r for r in csv_rows(DATA/'sources.csv')};rows=[{**source[r['path']],**r}for r in read_manifest(DATA/'manifest.csv')];train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val'];labels=list(json.loads((DATA/'labels.json').read_text(encoding='utf8'))['labels']);assert len(labels)==16
 return train,val,labels

@torch.inference_mode()
def predict(model,rows,labels,device='cuda'):
 loader=DataLoader(Images(ROOT,rows,labels,224,resize='letterbox'),batch_size=16);ys=[];xs=[];model.eval()
 for images,y in loader:xs.append(model(images.to(device)).float().cpu().numpy());ys.append(y.numpy())
 return np.concatenate(ys),np.concatenate(xs)

def export(output,name,model,meta,summary,val_logits,val_y):
 bundle=output/name/'bundle';bundle.mkdir(parents=True,exist_ok=True);torch.save(model.cpu().state_dict(),bundle/'weights.pt');calibration=calibrate_logits(val_logits,val_y)
 config=json.loads((DATA/'labels.json').read_text(encoding='utf8'));metadata={'schema_version':1,'task':'crop_identification','architecture':PLAN['architecture'],'labels':list(config['labels']),'label_names':config['labels'],'input_size':224,'normalization':'imagenet','resize':'letterbox','augmentation':'light','version':'crop-leaf-'+name+'-'+time.strftime('%Y%m%d-%H%M%S'),'threshold':calibration['threshold'],'margin':calibration['margin'],'temperature':calibration['temperature'],'validated':False,'development_only':True,'field_verified':False,'release_stage':'development','manifest_sha256':sha(DATA/'manifest.csv'),'training_config':{'data_root':str(ROOT),'manifest':str(DATA/'manifest.csv'),'labels':str(DATA/'labels.json'),'plan':PLAN},'teacher_weights_sha256':sha(TEACHER/'weights.pt'),'weights_sha256':sha(bundle/'weights.pt'),'validation':summary,'calibration':calibration,'scope':'crop species from author-labelled leaf/context as well as replay; leaf alone does not establish root skin cultivar; no new disease diagnosis'}
 write(bundle/'metadata.json',metadata);write(bundle/'calibration.json',calibration);np.savez_compressed(output/name/'best-validation-logits.npz',logits=val_logits,truth=val_y);return {'candidate':name,'bundle':bundle.resolve().relative_to(ROOT).as_posix(),'weights_sha256':sha(bundle/'weights.pt'),'metadata_sha256':sha(bundle/'metadata.json'),'validation':summary,'calibration':calibration}

def features(output,train,val,labels):
 model,meta=load_model('cuda');assert meta['labels']==labels;head=nn.Linear(model.head.in_features,16);head.load_state_dict({k:v.cpu()for k,v in model.head.state_dict().items()});model.head=nn.Identity();model.requires_grad_(False)
 identity={'teacher_weights':sha(TEACHER/'weights.pt'),'manifest':sha(DATA/'manifest.csv'),'labels':sha(DATA/'labels.json'),'source':sha(DATA/'sources.csv'),'code':{name:sha(ROOT/'ml/agrivision_ml'/name)for name in ['model.py','train.py','augmentation.py','linear_probe.py','preprocessing/images.py']},'input_size':224,'resize':'letterbox','normalization':'imagenet','train_views':2,'seed':42,'torch':str(torch.__version__),'head_features':head.in_features,'scope':'train/val only; no final/challenge features'};path=output/'features.npz';side=output/'features.json'
 if path.exists():
  validate_source_images(ROOT,train+val);saved=json.loads(side.read_text(encoding='utf8'));digest=saved.pop('features_sha256');assert identity==saved and digest==sha(path);data=dict(np.load(path))
 else:
  x,y=encode(model,ROOT,train,labels,224,batch_size=16,device='cuda');seed();ax,ay=encode(model,ROOT,train,labels,224,training=True,batch_size=16,device='cuda');vx,vy=encode(model,ROOT,val,labels,224,batch_size=16,device='cuda');data={'train_x':np.concatenate([x,ax]),'train_y':np.concatenate([y,ay]),'val_x':vx,'val_y':vy};np.savez_compressed(path,**data);write(side,{**identity,'features_sha256':sha(path)})
 del model;gc.collect();torch.cuda.empty_cache();return data,head,meta

def head_training(output,train,val,labels):
 data,initial,meta=features(output,train,val,labels);x=torch.tensor(data['train_x']);y=torch.tensor(data['train_y']);vx=torch.tensor(data['val_x']);vy=data['val_y'];replay=torch.tensor([r['pool']=='replay'for r in train]*2);w=sampling_weights(train).repeat(2);reference=initial(x).detach();baseline_logits=initial(vx).detach().numpy();baseline=val_summary(vy,baseline_logits,val);write(output/'baseline-validation.json',baseline);best={'name':'unchanged_current16','score':baseline['score'],'report':baseline,'state':initial.state_dict(),'logits':baseline_logits};search=[]
 for anchor in PLAN['head']['anchor_values']:
  seed();head=nn.Linear(initial.in_features,16);head.load_state_dict(initial.state_dict());optimizer=torch.optim.AdamW(head.parameters(),lr=PLAN['head']['lr'],weight_decay=.01);generator=torch.Generator().manual_seed(42);history=[];stale=0;local=-1.
  for epoch in range(PLAN['head']['epochs']):
   head.train();indices=torch.multinomial(w,PLAN['head']['draws'],replacement=True,generator=generator)
   for selected in indices.split(PLAN['head']['batch_size']):
    logits=head(x[selected]);ce=F.cross_entropy(logits,y[selected],label_smoothing=.03);kd=retention_kd(logits,reference[selected],replay[selected]);l2=sum((p-p0.detach()).square().sum()for p,p0 in zip(head.parameters(),initial.parameters()))/16;loss=ce+.5*kd+anchor*l2;optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step()
   head.eval();logits=head(vx).detach().numpy();r=val_summary(vy,logits,val,baseline);r.update(epoch=epoch+1,anchor=anchor);history.append(r)
   if r['retention_eligible']and r['score']>local:local=r['score'];stale=0
   else:stale+=1
   if r['retention_eligible']and r['score']>best['score']:best={'name':'anchored-head','score':r['score'],'report':r,'state':{k:v.detach().clone()for k,v in head.state_dict().items()},'logits':logits.copy()}
   if stale>=PLAN['head']['patience']:break
  write(output/('head-anchor-'+str(anchor)+'.json'),history);search.append({'anchor':anchor,'epochs':len(history),'best_eligible_score':local});print('HEAD',anchor,'epochs',len(history),'best',local,flush=True)
 model,_=load_model();model.head.load_state_dict(best['state']);receipt=export(output,'head',model,meta,best['report'],best['logits'],vy);write(output/'head-training.json',{'search':search,'selected':best['name'],'receipt':receipt});return receipt,baseline

class IndexedImages(Images):
 def __getitem__(self,index):image,target=super().__getitem__(index);return image,target,index

def tail_training(output,train,val,labels,baseline):
 seed();model,meta=load_model('cuda');teacher,_=load_model('cuda');teacher.requires_grad_(False);model.requires_grad_(False)
 for block in model.blocks[-2:]:block.requires_grad_(True)
 model.norm.requires_grad_(True);model.head.requires_grad_(True)
 head_ids={id(p)for p in model.head.parameters()};optimizer=torch.optim.AdamW([{'params':[p for p in model.parameters()if p.requires_grad and id(p)not in head_ids],'lr':1e-6},{'params':model.head.parameters(),'lr':1e-5}],weight_decay=.01)
 dataset=IndexedImages(ROOT,train,labels,224,True,resize='letterbox',augmentation='light');sampler=WeightedRandomSampler(sampling_weights(train),6000,replacement=True,generator=torch.Generator().manual_seed(42));loader=DataLoader(dataset,batch_size=8,sampler=sampler,num_workers=0);mask=torch.tensor([r['pool']=='replay'for r in train]);history=[];best=-1;stale=0;state_path=output/'tail-selected.pt';best_logits=None;best_y=None;best_report=None
 for epoch in range(6):
  start=time.time();model.train()
  for step,(images,target,indices)in enumerate(loader):
   images=images.cuda();target=target.cuda();replay=mask[indices].cuda();optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=model(images);reference=torch.zeros_like(logits)
    if replay.any():
     with torch.no_grad():reference[replay]=teacher(images[replay])
    loss=F.cross_entropy(logits,target,label_smoothing=.03)+.5*retention_kd(logits,reference,replay)
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
   if(step+1)%200==0:print('TAIL',epoch+1,step+1,'/',len(loader),flush=True)
  y,logits=predict(model,val,labels);report=val_summary(y,logits,val,baseline);report.update(epoch=epoch+1,seconds=time.time()-start);history.append(report)
  if report['retention_eligible']and report['score']>best:best=report['score'];stale=0;torch.save(model.cpu().state_dict(),state_path);model.cuda();best_y=y;best_logits=logits;best_report=report
  else:stale+=1
  write(output/'tail-training.json',history);print('TAIL_VAL',epoch+1,report['score'],report['retention_eligible'],report['seconds'],flush=True)
  if stale>=2:break
 del teacher;gc.collect();torch.cuda.empty_cache()
 if best_report is None:
  write(output/'tail-no-eligible.json',{'reason':'No epoch retains current16 validation accuracy/F1 within .005; no final prediction or promotion'});del model;gc.collect();torch.cuda.empty_cache();return None
 model.cpu().load_state_dict(torch.load(state_path,map_location='cpu',weights_only=True));receipt=export(output,'tail',model,meta,best_report,best_logits,best_y);del model;gc.collect();torch.cuda.empty_cache();return receipt

def resume_head(output):
 paths=[output/'features.npz',output/'features.json',output/'baseline-validation.json',output/'head/bundle/weights.pt',output/'head/bundle/metadata.json',output/'head/best-validation-logits.npz']
 if not all(p.is_file()for p in paths)or(output/'tail-training.json').exists()or(output/'training-complete.json').exists():raise RuntimeError('Resume is only for completed head export before any tail training')
 metadata=json.loads((output/'head/bundle/metadata.json').read_text(encoding='utf8'));assert sha(output/'head/bundle/weights.pt')==metadata['weights_sha256']
 baseline=json.loads((output/'baseline-validation.json').read_text(encoding='utf8'));receipt={'candidate':'head','bundle':(output/'head/bundle').resolve().relative_to(ROOT).as_posix(),'weights_sha256':sha(output/'head/bundle/weights.pt'),'metadata_sha256':sha(output/'head/bundle/metadata.json'),'validation':metadata['validation'],'calibration':metadata['calibration']}
 write(output/'head-training.json',{'restored_completed_export':True,'receipt':receipt,'preserved_head_stage_files':{p.name:sha(p)for p in paths}});return receipt,baseline

def run(args):
 torch.set_num_threads(4);seed();output=args.output;output.mkdir(parents=True,exist_ok=True)
 if(output/'recipe-lock.json').exists()and not args.resume_after_export_path_fix:raise FileExistsError('Experiment already locked; no silent restart/overwrite')
 report=json.loads((DATA/'manifest.report.json').read_text(encoding='utf8'));assert sha(DATA/'manifest.csv')==report['manifest_sha256']and sha(DATA/'sources.csv')==report['sources_sha256']and sha(DATA/'labels.json')==report['labels_sha256'];train,val,labels=inputs()
 lock={'plan':PLAN,'manifest':sha(DATA/'manifest.csv'),'sources':sha(DATA/'sources.csv'),'labels':sha(DATA/'labels.json'),'teacher_weights':sha(TEACHER/'weights.pt'),'teacher_metadata':sha(TEACHER/'metadata.json'),'runner':sha(Path(__file__)),'torch':str(torch.__version__),'GPU':torch.cuda.get_device_name(0),'test_or_challenge_predictions_seen':False};start=time.time()
 if args.resume_after_export_path_fix:
  original=json.loads((output/'recipe-lock.json').read_text(encoding='utf8'))
  for key in ['plan','manifest','sources','labels','teacher_weights','teacher_metadata','torch','GPU']:assert original[key]==lock[key]
  head,baseline=resume_head(output);write(output/'execution-amendment-export-path.json',{'reason':'Head export completed, then receipt failed because relative path was compared to absolute ROOT. Only path serialization resolved; explicit resume skips existing feature/head stages.','original_runner_sha256':original['runner'],'fixed_runner_sha256':lock['runner'],'original_recipe_lock_sha256':sha(output/'recipe-lock.json'),'head_receipt':head,'head_features_recomputed':False,'head_retrained':False,'test_or_challenge_predictions_seen':False})
 else:
  write(output/'recipe-lock.json',lock);head,baseline=head_training(output,train,val,labels)
 tail=tail_training(output,train,val,labels,baseline);receipts=[head]+([tail]if tail else[]);selected=max(receipts,key=lambda r:r['validation']['score']);write(output/'selection-before-final.json',{'selected':selected,'candidates':receipts,'selection':'combined replay/leaf validation only','test_or_challenge_predictions_seen':False,'recipe_sha256':sha(output/'recipe-lock.json')});write(output/'training-complete.json',{'seconds':time.time()-start,'selected':selected['candidate'],'weights_sha256':selected['weights_sha256'],'old_weights_unchanged':sha(TEACHER/'weights.pt')==lock['teacher_weights'],'no_final_inference':True});print('COMPLETE',selected['candidate'],time.time()-start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-after-export-path-fix',action='store_true');run(p.parse_args())
