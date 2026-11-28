"""Read-only frozen16 baseline on new source cohorts only; never replay original779."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gc,hashlib,importlib.util,json,sys
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path.cwd()))
from ml.agrivision_ml.inference import Predictor,rejection_indices
from final_identity import assert_calibration_locked,assert_active_locked
base=Path('artifacts/experiments/crop-expansion/round2')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def csv_rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

def group_counts(records):
 grouped=defaultdict(list)
 for row in records:grouped[row['group']].append(row['correct'])
 return {'n':len(records),'correct':sum(row['correct']for row in records),'groups':len(grouped),'group_mean_accuracy':float(np.mean([np.mean(values)for values in grouped.values()]))if grouped else None}

def main():
 if not(base/'comparison.json').exists()or not(base/'root-v2-comparison.json').exists():raise RuntimeError('Complete fixed A/B/C source and root finals first')
 selection=assert_calibration_locked(base)['selected_by_development_val_only'];assert_active_locked(base)
 baseline=read(base/'frozen16-baseline-identity.json');bundle=Path(baseline['bundle'])
 if digest(bundle/'weights.pt')!=baseline['weights_sha256']or digest(bundle/'metadata.json')!=baseline['metadata_sha256']:raise RuntimeError('Historical frozen16 baseline changed')
 cohort_lock=read(base/'final-cohorts-lock.json');root_lock=read(base/'root-v2-cohort-lock.json')
 sets={'new-source-challenge':(Path(cohort_lock['report_arguments']['--challenge']),Path(cohort_lock['report_arguments']['--challenge-sources'])),
       'root-challenge-v2':(Path(root_lock['manifest']),Path(root_lock['sources']))}
 for path,expected in cohort_lock['files'].items():
  if digest(path)!=expected:raise RuntimeError('Fixed final cohort changed')
 if digest(sets['root-challenge-v2'][0])!=root_lock['manifest_sha256']or digest(sets['root-challenge-v2'][1])!=root_lock['sources_sha256']:raise RuntimeError('Root final identity changed')
 shared=module('source_baseline_shared',base/'run_finetune.py');stress=module('source_baseline_stress',base/'stress_report.py')
 output=base/'frozen16-source-baseline';output.mkdir(exist_ok=True)
 predictor=Predictor(bundle,'cuda');labels=predictor.labels
 expected=list(read('data/crop-identification/expansion/round2/prepared/labels.json')['labels'])
 if labels!=expected:raise ValueError('Historical baseline uses a different16-class order')
 summary={'baseline_identity':baseline,'selected_candidate_before_sources':selection,'scope':'Historical frozen16 baseline on the exact same new-source photographs. Not a fourth selectable model, no retraining or calibration, no779 replay. This compares whole methods with different training data/adaptation; not architecture-only causality. Pixel745 uses author-GT-box plant ROI, not full-phone-image detection accuracy. Root-v2 is separate.','cohorts':{}}
 torch.set_num_threads(4)
 for name,(manifest,sources)in sets.items():
  rows=shared.enrich(shared.read_manifest(manifest),sources)
  identity={'weights_sha256':baseline['weights_sha256'],'metadata_sha256':baseline['metadata_sha256'],'manifest_sha256':digest(manifest),'sources_sha256':digest(sources)}
  cached=output/('evaluation-'+name+'.json')
  if cached.exists():
   result=read(cached)
   if result['identity']!=identity:raise RuntimeError('Existing baseline cohort identity differs')
   baseline_rows=csv_rows(output/('predictions-'+name+'.csv'))
   for row in baseline_rows:row['correct']=int(row['correct'])
  else:
   target,logits=shared.predict(predictor.model,Path('data'),rows,labels,predictor.metadata['input_size'],8)
   predicted=logits.argmax(1);result=shared.validation_report(target,logits,labels);result['identity']=identity;result['breakdowns']={}
   baseline_rows=[{**row,'true':labels[truth],'predicted':labels[pred],'correct':int(truth==pred)}for row,truth,pred in zip(rows,target,predicted)]
   result['group_statistics']=group_counts(baseline_rows)
   for field in ['source','domain','root_variant']:
    result['breakdowns'][field]={}
    for value in sorted({row.get(field,'unspecified')or'unspecified'for row in rows}):
     mask=np.asarray([(row.get(field,'unspecified')or'unspecified')==value for row in rows]);item=shared.scored(target[mask],predicted[mask],labels);item.update(group_counts([r for r in baseline_rows if(r.get(field,'unspecified')or'unspecified')==value]));result['breakdowns'][field][value]=item
   np.savez_compressed(output/('raw-logits-'+name+'.npz'),targets=target,logits=logits,paths=np.asarray([row['path']for row in rows]),labels=np.asarray(labels))
   columns=['path','sha256','group','true','predicted','correct','source','domain','root_variant']
   with(output/('predictions-'+name+'.csv')).open('w',encoding='utf-8-sig',newline='')as stream:
    writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(baseline_rows)
   dump(cached,result)
  paired={};index={r['path']:r for r in baseline_rows}
  for candidate in ['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']:
   current=csv_rows(base/candidate/('predictions-'+name+'.csv'))
   if {r['path']for r in current}!=set(index):raise RuntimeError('Source comparison uses different photographs')
   counts=Counter()
   for row in current:
    old=index[row['path']]
    if row['true']!=old['true']:raise RuntimeError('Source comparison ground truth differs')
    before=bool(int(old['correct']));after=bool(int(row['correct']))
    counts['both_correct'if before and after else'baseline_only_correct'if before else'candidate_only_correct'if after else'both_wrong']+=1
   counts['net_additional_correct']=counts['candidate_only_correct']-counts['baseline_only_correct'];paired[candidate]=dict(counts)
  summary['cohorts'][name]={'baseline':result,'paired_against_candidates':paired}
  print(json.dumps({'cohort':name,'baseline_accuracy':result['accuracy'],'baseline_present_macro_f1':result['present_class_macro_f1'],'paired':paired}),flush=True)
 # A descriptive unsupported-class test at the unchanged prototype gates. These
 # gates were not independently calibrated like A/B/C and are not directly causal.
 stress_manifest=Path(cohort_lock['stress_arguments']['--manifest']);stress_sources=Path(cohort_lock['stress_arguments']['--sources'])
 rows=shared.enrich(shared.read_manifest(stress_manifest),stress_sources)
 if {row['label']for row in rows}&set(labels):raise ValueError('Unsupported stress includes known labels')
 stress_identity={'weights_sha256':baseline['weights_sha256'],'metadata_sha256':baseline['metadata_sha256'],'manifest_sha256':digest(stress_manifest),'sources_sha256':digest(stress_sources)}
 cached=output/'unsupported-stress.json'
 if cached.exists():
  result=read(cached)
  if result['identity']!=stress_identity:raise RuntimeError('Historical stress identity differs')
 else:
  loader=DataLoader(stress.Pictures(Path('data'),rows,predictor.transform),batch_size=8,num_workers=0,shuffle=False);raw=[]
  with torch.inference_mode():
   for images in loader:raw.append(predictor.model(images.cuda()).float().cpu())
  logits=torch.cat(raw);scores=(logits/float(predictor.metadata.get('temperature',1.))).softmax(1);top,positions=scores.topk(2,dim=1);excluded=set(rejection_indices(predictor.metadata));threshold=float(predictor.metadata['threshold']);gap=float(predictor.metadata['margin'])
  records=[{**row,'unsupported_label':row['label'],'predicted':labels[idx[0]],'confidence':values[0],'margin':values[0]-values[1],'accepted':idx[0]not in excluded and values[0]>=threshold and values[0]-values[1]>=gap}for row,values,idx in zip(rows,top.tolist(),positions.tolist())]
  result={'identity':stress_identity,'gate_status':'original prototype gates retained; not independently calibrated like A/B/C; differences cannot isolate architecture effects','threshold':threshold,'margin':gap,'temperature':predictor.metadata.get('temperature',1.),'overall':stress.stats(records),'by_unsupported_class':{value:stress.stats([r for r in records if r['label']==value])for value in sorted({r['label']for r in records})}}
  np.savez_compressed(output/'unsupported-stress-raw-logits.npz',logits=logits.numpy(),paths=np.asarray([r['path']for r in rows]),labels=np.asarray(labels),unsupported_labels=np.asarray([r['label']for r in rows]));dump(cached,result)
 summary['unsupported_stress_descriptive_only']=result
 dump(output/'source-only-comparison.json',summary)
 if digest(bundle/'weights.pt')!=baseline['weights_sha256']or digest(bundle/'metadata.json')!=baseline['metadata_sha256']:raise RuntimeError('Historical baseline was modified')
 del predictor;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
