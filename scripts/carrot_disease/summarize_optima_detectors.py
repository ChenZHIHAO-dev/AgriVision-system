"""Offline A/B validation summary. Never runs a model or reads final predictions."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/experiments/carrot-disease'
RECORDED=ROOT/'scripts/carrot_disease/recorded'
CANDIDATES={'A':'optima-mobilenet-detector','B':'optima-resnet50-v2-detector'}
def sha(p):
 with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 results={}
 for name,folder in CANDIDATES.items():
  out=BASE/folder;complete=read(out/'training-complete.json');recipe=read(out/'execution-recipe.json');selection=read(out/'selection.json');point=read(out/'validation-operating-point.json');meta=read(out/'metadata.json')
  for key,filename in [('weights_sha256','weights.pt'),('metadata_sha256','metadata.json'),('selection_sha256','selection.json'),('operating_point_sha256','validation-operating-point.json'),('recipe_sha256','execution-recipe.json')]:
   if complete[key]!=sha(out/filename):raise RuntimeError('Completed artifact identity differs: '+folder+'/'+filename)
  if sha(ROOT/'scripts/carrot_disease'/('train_optima_detector.py'if name=='A'else'train_optima_resnet_detector.py'))!=recipe['training_script_sha256']:raise RuntimeError('Training script changed')
  if sha(ROOT/'scripts/carrot_disease/detection_metrics.py')!=recipe['metrics_script_sha256']:raise RuntimeError('Metric implementation changed')
  if sha(ROOT/'data/carrot/optima-detection/prepared/manifest.json')!=recipe['manifest_sha256']:raise RuntimeError('Data manifest changed')
  for split,expected in recipe['coco_ground_truth_sha256'].items():
   if sha(ROOT/'data/carrot/optima-detection/prepared'/('coco-'+split+'.json'))!=expected:raise RuntimeError('COCO ground truth changed')
  if(out/'test-predictions.json').exists()or(out/'evaluation-test.json').exists():raise RuntimeError('Cannot claim final date unconsumed: final artifact exists')
  if meta['threshold_selection_eligible']!=point['eligible']or meta['threshold']!=point['threshold']:raise RuntimeError('Validation eligibility/threshold differs')
  supported=[p for p in point['grid']if p['tp']>=20];best_supported=max(supported,key=lambda p:(p['precision'],p['recall'],p['threshold']))if supported else None
  results[name]={'architecture':recipe['architecture'],'min_size':recipe['min_size'],'max_size':recipe['max_size'],'epochs_run':complete['epochs_run'],'best_epoch':selection['best_epoch'],'training_seconds':complete['seconds'],'validation_metrics':selection['val_metrics'],'validation_threshold_eligible':point['eligible'],'threshold':point['threshold'],'descriptive_highest_precision_with_tp_at_least20':best_supported,'cuda_peak_allocated_bytes':complete['cuda_peak_allocated_bytes'],'weights_bytes':(out/'weights.pt').stat().st_size,'identities':{filename:sha(out/filename)for filename in ['execution-recipe.json','training-complete.json','weights.pt','metadata.json','selection.json','validation-operating-point.json']},'final_date_forwarded':False}
  recorded=RECORDED/folder;recorded.mkdir(parents=True,exist_ok=True)
  for filename in ['execution-recipe.json','training-complete.json','metadata.json','selection.json','validation-operating-point.json','history.json']:
   shutil.copyfile(out/filename,recorded/filename)
 ranked=sorted(results,key=lambda k:results[k]['validation_metrics']['AP50'],reverse=True);eligible=[k for k in ranked if results[k]['validation_threshold_eligible']]
 report={'task':'disease_detection','foreground_labels':['carrot_alternaria_leaf_blight'],'candidate_selection_metric':'held-out September24 AP50; candidates ranked only by validation','validation_rank':ranked,'eligible_candidate_for_final':eligible[0]if eligible else None,'activation_decision':'no_eligible_validation_candidate'if not eligible else'final_not_evaluated_pending_gate','final_date':'2021-09-02','final_date_forwarded':False,'candidates':results,'scope':['A and B are real full-backbone foreground/background detectors; no healthy class is invented.','B is validation-informed, changes architecture/pyramid/resolution/proposal count jointly; not an isolated causal architecture comparison.','Only three date groups from one French industrial-camera source; no Henan or independent-farm claim.','Final-date frames and annotations were audited before prediction, but neither candidate ran a final-date forward or computed its metrics.','No root disease, Cercospora, healthy diagnosis, calibrated pathology probability or deployment readiness is established.']}
 (BASE/'comparison-validation-only.json').write_text(json.dumps(report,indent=2),encoding='utf-8');lines=['# Carrot Alternaria lesion detection: completed validation-only experiments','','No final-date prediction or metric was computed. Final-date data underwent pre-prediction source/identity review only. No active model or registry was replaced.','','| Candidate | Epochs / best | Validation AP50 | Validation AP50:95 | Eligible P>=.80 and TP>=20 |','| --- | --- | --- | --- | --- |']
 for name,r in results.items():lines.append(f"| {name}: {r['architecture']} | {r['epochs_run']} / {r['best_epoch']} | {r['validation_metrics']['AP50']:.6f} | {r['validation_metrics']['AP50_95']:.6f} | {r['validation_threshold_eligible']} |")
 lines+=['','Decision: '+report['activation_decision']+'. The score .99 used when no validation threshold qualifies is a hold placeholder, not a calibrated operating point.','','The fixed localization gate remains AP50>=.50, AP50:95>=.25, precision>=.80 and recall>=.50. No90%classification accuracy is claimed for a detector.','','TRAIN291frames/1520boxes, validation197/577, reserved final151/378; only one conservative date group in each partition. Industrial colour/exposure and target-size shifts are documented observations, not proven causal explanations of low AP.','','See comparison-validation-only.json and scripts/carrot_disease/SOURCE_AUDIT.md for hashes, exclusions and boundaries.']
 (BASE/'RESULTS-validation-only.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copyfile(BASE/'comparison-validation-only.json',RECORDED/'comparison-validation-only.json');shutil.copyfile(BASE/'RESULTS-validation-only.md',RECORDED/'RESULTS-validation-only.md');print(json.dumps({'decision':report['activation_decision'],'rank':ranked,'candidates':{k:{'val_AP50':v['validation_metrics']['AP50'],'val_AP50_95':v['validation_metrics']['AP50_95'],'eligible':v['validation_threshold_eligible']}for k,v in results.items()},'report_sha256':sha(BASE/'comparison-validation-only.json')}),flush=True)
if __name__=='__main__':main()
