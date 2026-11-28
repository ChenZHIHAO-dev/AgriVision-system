"""Offline fixed-gate metrics from stored final logits. Executes no image/model forward."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from final_identity import assert_calibration_locked,assert_active_locked
base=Path('artifacts/experiments/crop-expansion/round2')
CANDIDATES=['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']
COHORTS=['development-validation','development-test','seen-source-train-fit','frozen-779','new-source-challenge','root-challenge-v2']
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def metrics(records):
 n=len(records);kept=[r for r in records if r['accepted']];groups=defaultdict(list)
 for r in records:groups[r['group']].append(r)
 return {'n':n,'correct':sum(r['correct']for r in records),'argmax_accuracy':sum(r['correct']for r in records)/n if n else None,'accepted':len(kept),'accepted_correct':sum(r['correct']for r in kept),'coverage':len(kept)/n if n else None,'accepted_accuracy':sum(r['correct']for r in kept)/len(kept)if kept else None,'groups':len(groups),'group_mean_argmax_accuracy':float(np.mean([np.mean([r['correct']for r in group])for group in groups.values()]))if groups else None,'group_mean_coverage':float(np.mean([np.mean([r['accepted']for r in group])for group in groups.values()]))if groups else None,'accepted_by_predicted_crop':{label:{'n':sum(r['predicted']==label for r in kept),'correct':sum(r['predicted']==label and r['correct']for r in kept)}for label in sorted({r['predicted']for r in kept})},'gate_boundary_within_1e_6':sum(r['near_boundary']for r in records)}
def main():
 if not(base/'root-v2-comparison.json').exists():raise RuntimeError('Complete all fixed final cohorts before selective summaries')
 lock=assert_calibration_locked(base);assert_active_locked(base)
 cohort_lock=read(base/'final-cohorts-lock.json');root_lock=read(base/'root-v2-cohort-lock.json')
 paths=[cohort_lock['report_arguments']['--sources'],'data/crop-identification/expansion/round2/prepared/frozen-final779-sources.csv',cohort_lock['report_arguments']['--challenge-sources'],root_lock['sources']]
 sources={}
 for path in paths:
  for row in rows(path):
   if row['path']in sources and(sources[row['path']]['group']!=row['group']or sources[row['path']]['label']!=row['label']):raise RuntimeError('Source identity is ambiguous across cohorts')
   sources[row['path']]=row
 summary={'scope':'Post-hoc arithmetic at already-locked val-selected temperature/threshold/margin; no re-fit, image/model forward, gate tuning or architecture selection. All argmax denominators remain full cohort; accepted accuracy has its own smaller denominator. Training fit is resubstitution. Pixel author-bbox ROI is classification only, not full-phone-image detection. Commons official1024 true-root derivatives are separate from plant ROI.','selected_before_final':lock['selected_by_development_val_only'],'candidates':{}}
 torch.set_num_threads(2)
 for candidate in CANDIDATES:
  folder=base/candidate;metadata=read(folder/'bundle/metadata.json');labels=metadata['labels'];threshold=float(metadata['threshold']);gap=float(metadata['margin']);temperature=float(metadata['temperature'])
  report={'weights_sha256':digest(folder/'bundle/weights.pt'),'metadata_sha256':digest(folder/'bundle/metadata.json'),'temperature':temperature,'threshold':threshold,'margin':gap,'cohorts':{},'calibration_receipt':read(folder/'val-calibration-receipt.json')['report']}
  excluded={i for i,label in enumerate(labels)if label in {'other','unknown'}}
  for name in COHORTS:
   with np.load(folder/('logits-'+name+'.npz'),allow_pickle=False)as cache:
    truth=cache['targets'];raw=cache['logits'];input_paths=cache['paths'].tolist()
    if cache['labels'].tolist()!=labels:raise RuntimeError('Cached logits label identity differs')
   if not(len(truth)==len(raw)==len(input_paths)):raise RuntimeError('Cached logits dimensions differ')
   scores=(torch.from_numpy(raw).float()/temperature).softmax(1);values,positions=scores.topk(2,dim=1)
   predictions=[]
   for path,target,top,idx in zip(input_paths,truth.tolist(),values.tolist(),positions.tolist()):
    source=sources[path]
    if labels[target]!=source['label']:raise RuntimeError('Cached target differs from source ground truth')
    confidence=top[0];margin=top[0]-top[1]
    predictions.append({**source,'true':labels[target],'predicted':labels[idx[0]],'correct':idx[0]==target,'confidence':confidence,'margin':margin,'accepted':idx[0]not in excluded and confidence>=threshold and margin>=gap,'near_boundary':abs(confidence-threshold)<1e-6 or abs(margin-gap)<1e-6})
   expected=read(folder/('evaluation-'+name+'.json'))
   item=metrics(predictions)
   if abs(item['argmax_accuracy']-expected['accuracy'])>1e-12:raise RuntimeError('Raw logits and final argmax report differ')
   item['old14']=metrics([r for r in predictions if r['true']in labels[:14]])
   item['new2']=metrics([r for r in predictions if r['true']in labels[14:]])
   for field in ['source','domain','root_variant','true']:
    item['by_'+field]={value:metrics([r for r in predictions if(r.get(field)or'unspecified')==value])for value in sorted({r.get(field)or'unspecified'for r in predictions})}
   item['cached_rows']=len(predictions);report['cohorts'][name]=item
  summary['candidates'][candidate]=report
 dump(base/'selective-metrics.json',summary)
 lines=['# Fixed-gate selective results','',summary['scope'],'','Val-only winner: `'+summary['selected_before_final']+'`. Selective metrics never replace full-cohort argmax quality.','']
 for cohort in COHORTS:
  lines+=['## '+cohort,'','|Candidate|Argmax correct / N|Argmax accuracy|Accepted correct / N accepted|Accepted accuracy|Coverage|Groups|','|---|---:|---:|---:|---:|---:|---:|']
  for candidate in CANDIDATES:
   d=summary['candidates'][candidate]['cohorts'][cohort]
   accuracy='-'if d['accepted_accuracy']is None else f"{d['accepted_accuracy']:.2%}"
   lines.append(f"|{candidate}|{d['correct']}/{d['n']}|{d['argmax_accuracy']:.2%}|{d['accepted_correct']}/{d['accepted']}|{accuracy}|{d['coverage']:.2%}|{d['groups']}|")
  lines.append('')
 lines+=['Metadata gates were chosen only on749 validation images. New-class validation support is15 photos from10 iNaturalist groups, so this is not an independent new-crop or unknown-crop guarantee. No field-validation or export-approval flag was changed.','']
 (base/'SELECTIVE.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps({'selected':summary['selected_before_final'],'saved':'selective-metrics.json and SELECTIVE.md'}),flush=True)
if __name__=='__main__':main()
