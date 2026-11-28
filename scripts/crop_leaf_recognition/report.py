"""One-time fixed-winner/baseline report. Never select or calibrate using final data."""
from __future__ import annotations
import argparse,csv,gc,hashlib,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ml.agrivision_ml.inference import Predictor
from ml.agrivision_ml.train import read_manifest,metrics
from scripts.crop_leaf_recognition.train import ROOT,DATA,TEACHER,predict,scored

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def probabilities(logits,meta):return torch.softmax(torch.tensor(logits)/float(meta['temperature']),1).numpy()
def accept(p,meta):
 v=np.sort(p,axis=1);return(v[:,-1]>=meta['threshold'])&((v[:,-1]-v[:,-2])>=meta['margin'])

def summary(truth,logits,items,meta):
 r=scored(truth,logits,len(meta['labels']));p=probabilities(logits,meta);keep=accept(p,meta);pred=logits.argmax(1);r['groups']=len({x['group']for x in items});r['images']=len(items);r['recognized']={'accepted':int(keep.sum()),'correct':int(((pred==truth)&keep).sum()),'coverage':float(keep.mean()),'accuracy':float((pred[keep]==truth[keep]).mean())if keep.any()else None,'threshold':meta['threshold'],'margin':meta['margin'],'temperature':meta['temperature']}
 r['per_class']={}
 for i,label in enumerate(meta['labels']):
  mask=truth==i
  if not mask.any():continue
  accepted_mask=mask&keep;r['per_class'][label]={'images':int(mask.sum()),'groups':len({items[j]['group']for j in np.flatnonzero(mask)}),'recall':float((pred[mask]==i).mean()),'accepted':int(accepted_mask.sum()),'accepted_correct':int(((pred==i)&accepted_mask).sum()),'recognized_coverage':float(keep[mask].mean()),'accepted_accuracy':float((pred[accepted_mask]==i).mean())if accepted_mask.any()else None}
 return r

def evaluate_cohort(predictor,items,out,name):
 truth,logits=predict(predictor.model,items,predictor.labels,'cuda');report=summary(truth,logits,items,predictor.metadata);report['domains']={}
 for domain in sorted({r.get('domain')or'unspecified'for r in items}):
  mask=np.array([(r.get('domain')or'unspecified')==domain for r in items]);selected=[r for r,yes in zip(items,mask)if yes];report['domains'][domain]=summary(truth[mask],logits[mask],selected,predictor.metadata)
 report['sources']={}
 for source in sorted({r.get('source')or'unspecified'for r in items}):
  mask=np.array([(r.get('source')or'unspecified')==source for r in items]);selected=[r for r,yes in zip(items,mask)if yes];report['sources'][source]=summary(truth[mask],logits[mask],selected,predictor.metadata)
 p=probabilities(logits,predictor.metadata);keep=accept(p,predictor.metadata);pred=logits.argmax(1)
 with(out/(name+'-predictions.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  fields=['path','sha256','group','true_label','predicted_label','accepted','domain','source','raw_logits','probabilities'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for row,raw,pr,idx,yes in zip(items,logits,p,pred,keep):w.writerow({'path':row['path'],'sha256':row['sha256'],'group':row['group'],'true_label':row['label'],'predicted_label':predictor.labels[idx],'accepted':bool(yes),'domain':row.get('domain',''),'source':row.get('source',''),'raw_logits':json.dumps(raw.tolist()),'probabilities':json.dumps(pr.tolist())})
 save(out/(name+'-report.json'),report);return report

def compare_regressions(base,selected):
 gates={}
 for name in ['old779','root82','dev915']:
  before,after=base[name],selected[name];gates[name]={'accuracy_before':before['accuracy'],'accuracy_after':after['accuracy'],'presentF1_before':before['present_class_macro_f1'],'presentF1_after':after['present_class_macro_f1'],'pass':after['accuracy']+1e-12>=before['accuracy']and after['present_class_macro_f1']+1e-12>=before['present_class_macro_f1']}
  if name=='old779':
   drops={label:before['per_class'][label]['recall']-after['per_class'][label]['recall']for label in before['per_class']};gates[name]['per_class_recall_drop']=drops;gates[name]['pass']&=max(drops.values())<=.05+1e-12
 return gates

def leaf_scopes(cohorts,report):
 result=[]
 for cohort in cohorts:
  if cohort.get('role')!='independent_leaf':continue
  r=report[cohort['name']]
  for domain,stats in r['domains'].items():
   # Only caller's prediction-before-frozen QC declarations can designate a primary domain.
   if domain not in cohort.get('primary_domains',[]):continue
   counts=stats['per_class'];sufficient=[label for label,row in counts.items()if row['images']>=20]
   matrix=np.asarray(stats['confusion_matrix']).copy();qualified_indices=[i for i,label in enumerate(report['_labels'])if label in sufficient];matrix[[i for i in range(len(matrix))if i not in qualified_indices]]=0
   n=int(matrix.sum());qualified=metrics(matrix);f1=float(np.array(qualified['f1'])[qualified_indices].mean())if qualified_indices else None;accepted=sum(counts[l]['accepted']for l in sufficient);correct=sum(counts[l]['accepted_correct']for l in sufficient);recognized={'accepted':accepted,'correct':correct,'coverage':accepted/n if n else 0.,'accuracy':correct/accepted if accepted else None}
   result.append({'cohort':cohort['name'],'domain':domain,'adequate_labels':sufficient,'actual_class_counts':counts,'accuracy':stats['accuracy'],'present_class_macroF1':stats['present_class_macro_f1'],'recognized':stats['recognized'],'qualified_scope_metrics':{'images':n,'accuracy':qualified['accuracy'],'present_class_macroF1':f1,'recognized':recognized},'numeric_pass':bool(sufficient)and qualified['accuracy']>=.9 and f1>=.9 and min(counts[l]['recall']for l in sufficient)>=.8 and recognized['accuracy']is not None and recognized['accuracy']>=.95,'interpretation':'Domain-specific internal evidence only; sparse classes not validated, no pooling pure leaf with foliage/processed aerial to meet20.'})
 return result

def main(args):
 torch.set_num_threads(4);output=args.output.resolve();config=load(args.cohorts);assert config['frozen_before_predictions'];selection=load(output/'selection-before-final.json');policy=load(output/'pre-evaluation-policy-lock.json');chosen=selection['selected'];candidate=ROOT/chosen['bundle'];assert sha(candidate/'weights.pt')==chosen['weights_sha256']and sha(candidate/'metadata.json')==chosen['metadata_sha256'];assert sha(TEACHER/'weights.pt')==policy['baseline_weights_sha256']
 if(output/'report-cohorts-lock.json').exists():raise FileExistsError('Final report already started; no silent repeat')
 cohorts=[{'name':'old779','manifest':str((DATA/'frozen-final779.csv').relative_to(ROOT)),'role':'previously_seen_regression'},{'name':'root82','manifest':str((DATA/'root-regression82.csv').relative_to(ROOT)),'role':'previously_seen_root_regression'},{'name':'dev915','manifest':str((DATA/'manifest.csv').relative_to(ROOT)),'role':'previously_seen_16class_development_regression','split':'test'},{'name':'radish-held-leaf','manifest':str((DATA/'radish-same-source-held-leaf.csv').relative_to(ROOT)),'role':'same_source_prior_disease_test_transfer','domain':'same_source_leaf'},{'name':'radish-prior-mosaic','manifest':str((DATA/'radish-prior-disease-mosaic.csv').relative_to(ROOT)),'role':'same_source_prior_disease_external_transfer','domain':'same_source_leaf'}]+config['cohorts'];prepared={};identities=[]
 fixed=read_manifest(DATA/'manifest.csv')+rows(DATA/'frozen-final779.csv')+rows(DATA/'root-regression82.csv');blocked={key:{r[key]for r in fixed}for key in ['path','sha256','group']};development=[r for r in fixed if r.get('split')in ['train','val']];seen_new={key:set()for key in blocked}
 for cohort in cohorts:
  path=ROOT/cohort['manifest'];items=read_manifest(path)
  if cohort.get('manifest_sha256'):assert sha(path)==cohort['manifest_sha256']
  if cohort.get('sources'):
   source_path=ROOT/cohort['sources'];source={r['path']:r for r in rows(source_path)}
   if cohort.get('sources_sha256'):assert sha(source_path)==cohort['sources_sha256']
   items=[{**source[r['path']],**r}for r in items]
  if cohort.get('split'):items=[r for r in items if r['split']==cohort['split']]
  if cohort.get('domain'):items=[{**r,'domain':cohort['domain']}for r in items]
  if not cohort['role'].startswith('previously_seen'):
   for key in blocked:
    ids={r[key]for r in items};assert not ids&blocked[key],('New source overlaps fixed data',cohort['name'],key);assert not ids&seen_new[key],('New source cohorts overlap',cohort['name'],key);seen_new[key].update(ids)
  if not items:raise ValueError('Empty cohort '+cohort['name'])
  for r in items:
   image=(ROOT/r['path']).resolve();assert image.is_relative_to(ROOT)and sha(image)==r['sha256']
  prepared[cohort['name']]=items;identities.append({**cohort,'actual_manifest_sha256':sha(path),'actual_sources_sha256':sha(ROOT/cohort['sources'])if cohort.get('sources')else None,'images':len(items),'groups':len({r['group']for r in items})})
 save(output/'report-cohorts-lock.json',{'cohort_config_sha256':sha(args.cohorts),'policy_sha256':sha(output/'pre-evaluation-policy-lock.json'),'selection_sha256':sha(output/'selection-before-final.json'),'candidate_weights':chosen['weights_sha256'],'baseline_weights':sha(TEACHER/'weights.pt'),'cohorts':identities,'predictions_consulted':False});reports={};started=time.time()
 for name,bundle in [('baseline-current16',TEACHER),('selected-'+chosen['candidate'],candidate)]:
  predictor=Predictor(bundle,'cuda');out=output/'final'/name;out.mkdir(parents=True,exist_ok=True);reports[name]={'_labels':predictor.labels}
  for cohort in cohorts:print('FINAL',name,cohort['name'],len(prepared[cohort['name']]),flush=True);reports[name][cohort['name']]=evaluate_cohort(predictor,prepared[cohort['name']],out,cohort['name'])
  del predictor;gc.collect();torch.cuda.empty_cache()
 for item in identities:
  assert sha(ROOT/item['manifest'])==item['actual_manifest_sha256']
  if item.get('sources'):assert sha(ROOT/item['sources'])==item['actual_sources_sha256']
 before=reports['baseline-current16'];after=reports['selected-'+chosen['candidate']];regression=compare_regressions(before,after);scopes=leaf_scopes(cohorts,after);passing_labels=sorted({label for scope in scopes if scope['numeric_pass']for label in scope['adequate_labels']});result={'selected_by_validation_only':chosen['candidate'],'regression_checks':regression,'independent_leaf_scopes':scopes,'leaf_numerically_supported_labels':passing_labels,'all_regression_gates_pass':all(r['pass']for r in regression.values()),'field_verified':False,'active_weights_replaced':False,'model_or_gate_retuned_after_final':False,'scope_limit':'Only per-domain sufficiently supported labels can be considered for internal preview. Single leaf/foliage-only/processed aerial/same-source transfer remain separate. No automatic model activation.','seconds':time.time()-started,'identities':identities,'candidate_weights_sha256':chosen['weights_sha256']};save(output/'final-comparison.json',result);print(json.dumps(result,ensure_ascii=True),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--cohorts',type=Path,required=True);main(p.parse_args())
