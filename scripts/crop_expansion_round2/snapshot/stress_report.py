"""Report fixed-gate false accepts on unsupported crops. Never select models or gates."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,gc,hashlib,json,sys,time
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
sys.path.insert(0,str(Path.cwd()))
from ml.agrivision_ml.inference import Predictor,rejection_indices
from ml.agrivision_ml.preprocessing.images import decode_rgb
from final_identity import assert_calibration_locked,assert_active_locked,assert_cohorts_locked
base=Path('artifacts/experiments/crop-expansion/round2')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_csv(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def stats(rows):
 n=len(rows);accepted=sum(r['accepted']for r in rows);groups=defaultdict(list)
 for r in rows:groups[r['group']].append(r['accepted'])
 return {'n':n,'false_accepts':accepted,'false_accept_rate':accepted/n if n else None,'groups':len(groups),'group_mean_false_accept_rate':float(np.mean([np.mean(v)for v in groups.values()]))if groups else None,'top1_forced_label_counts':dict(Counter(r['predicted']for r in rows)),'top1_confidence_at_least_0_9':sum(r['confidence']>=.9 for r in rows)}
class Pictures(Dataset):
 def __init__(self,root,rows,transform):self.root=root;self.rows=rows;self.transform=transform
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  with decode_rgb((self.root/self.rows[i]['path']).read_bytes())as image:return self.transform(image)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--sources',type=Path,required=True);args=parser.parse_args()
 if not (base/'comparison.json').exists()or not (base/'val-calibration-complete.json').exists():raise RuntimeError('Run all fixed candidate/challenge reports and val calibration first')
 assert_calibration_locked(base);assert_active_locked(base);assert_cohorts_locked(base,sys.argv,'stress')
 root=Path('data').resolve();index={r['path']:r for r in read_csv(args.sources)}
 rows=[{**index.get(r['path'],{}),**r}for r in read_csv(args.manifest)]
 if not rows:raise ValueError('No unsupported stress images')
 development=read_csv(Path('data/crop-identification/expansion/round2/prepared/manifest.csv'))
 frozen=read_csv(Path('data/crop-identification/expansion/round2/prepared/frozen-final779.csv'))
 for field in ('path','sha256'):
  if {r[field]for r in rows}&{r[field]for r in development+frozen}:raise ValueError('Stress picture overlaps training/development/frozen final')
 for row in rows:
  p=(root/row['path']).resolve()
  if not p.is_relative_to(root)or digest(p)!=row['sha256']:raise ValueError('Stress image identity mismatch')
  if not row.get('group'):raise ValueError('Stress image has no observation group')
 output=base/'unsupported-stress';output.mkdir(exist_ok=True)
 models={c:base/c/'bundle'for c in ['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']}
 models['active14-baseline']=Path('artifacts/models/crop-identification')
 selected=json.loads((base/'selection-lock-before-calibration.json').read_text())['selected_by_development_val_only']
 summary={'scope':'unsupported Potato/Onion/Garlic/Brinjal species held out from16-class labels; some share the BanglaVeg acquisition source with training radish roots. Fixed validation-calibrated rejection gates only; no model, temperature, threshold or epoch selection. This is a stress test, not general open-world accuracy.','selected_before_stress':selected,'manifest_sha256':digest(args.manifest),'sources_sha256':digest(args.sources),'models':{}}
 torch.set_num_threads(4)
 for name,bundle in models.items():
  identity={'weights_sha256':digest(bundle/'weights.pt'),'metadata_sha256':digest(bundle/'metadata.json'),'manifest_sha256':summary['manifest_sha256'],'sources_sha256':summary['sources_sha256']}
  cached=output/(name+'.json')
  if cached.exists():
   result=json.loads(cached.read_text(encoding='utf-8'))
   if result['identity']!=identity:raise RuntimeError('Existing stress result identity differs')
   summary['models'][name]=result;continue
  predictor=Predictor(bundle,'cuda');labels=predictor.labels
  if {r['label']for r in rows}&set(labels):raise ValueError('Stress contains supported ground-truth classes')
  batch=12 if predictor.metadata['architecture']=='convnext_tiny' else 8
  loader=DataLoader(Pictures(root,rows,predictor.transform),batch_size=batch,num_workers=0,shuffle=False,pin_memory=True)
  raw=[];start=time.perf_counter()
  with torch.inference_mode():
   for images in loader:raw.append(predictor.model(images.cuda(non_blocking=True)).float().cpu())
  logits=torch.cat(raw);scores=(logits/float(predictor.metadata.get('temperature',1.))).softmax(1);values,positions=scores.topk(2,dim=1)
  excluded=set(rejection_indices(predictor.metadata));threshold=float(predictor.metadata['threshold']);gap=float(predictor.metadata['margin'])
  predictions=[]
  for row,top,idx in zip(rows,values.tolist(),positions.tolist()):
   confidence=top[0];margin=top[0]-top[1];predictions.append({**row,'unsupported_label':row['label'],'predicted':labels[idx[0]],'confidence':confidence,'margin':margin,'accepted':idx[0]not in excluded and confidence>=threshold and margin>=gap})
  result={'identity':identity,'threshold':threshold,'margin':gap,'temperature':predictor.metadata.get('temperature',1.),'seconds':time.perf_counter()-start,'overall':stats(predictions),'breakdowns':{}}
  for field in ('unsupported_label','source','domain','root_variant'):
   result['breakdowns'][field]={value:stats([r for r in predictions if(r.get(field)or'unspecified')==value])for value in sorted({r.get(field)or'unspecified'for r in predictions})}
  dump(cached,result)
  columns=['path','sha256','group','unsupported_label','predicted','confidence','margin','accepted','source','domain','root_variant']
  with(output/(name+'-predictions.csv')).open('w',encoding='utf-8-sig',newline='')as f:
   writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(predictions)
  np.savez_compressed(output/(name+'-raw-logits.npz'),logits=logits.numpy(),paths=np.asarray([r['path']for r in rows]),labels=np.asarray(labels),unsupported_labels=np.asarray([r['label']for r in rows]))
  summary['models'][name]=result;print(json.dumps({'model':name,**result['overall']}),flush=True)
  del predictor,logits,scores,values,positions,raw;gc.collect();torch.cuda.empty_cache()
 dump(output/'summary.json',summary)
 if json.loads((base/'selection-lock-before-calibration.json').read_text())['selected_by_development_val_only']!=selected:raise RuntimeError('Selection changed after stress')
if __name__=='__main__':main()
