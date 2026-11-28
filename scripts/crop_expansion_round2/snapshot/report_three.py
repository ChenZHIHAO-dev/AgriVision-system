"""One final reporting pass after all three fixed candidates and val-only calibration."""
from pathlib import Path
import importlib.util
import hashlib,json,sys
import numpy as np
if len(sys.argv)<2 or sys.argv[1]!='report':
 raise SystemExit('This wrapper is report-only. Train C with run_padded_finetune.py, never the A/B training loop.')
from final_identity import assert_calibration_locked,assert_active_locked,assert_cohorts_locked
base=Path(__file__).parent
assert_calibration_locked(base)
assert_active_locked(base)
assert_cohorts_locked(base,sys.argv,'report')
candidates=['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((base/'selection-lock-before-calibration.json').read_text(encoding='utf-8'))
if not (base/'val-calibration-complete.json').exists():raise RuntimeError('Complete frozen-policy val calibration before final reporting')
for candidate in candidates:
 if lock['candidate_sha256'][candidate]!=digest(base/candidate/'bundle/weights.pt'):raise RuntimeError('Selected candidate weights changed')
def module(name,file):
 spec=importlib.util.spec_from_file_location(name,file);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
original=module('round2_original',base/'run_finetune.py')
padded=module('round2_padded',base/'run_padded_finetune.py')
original.RECIPES.update(padded.RECIPES)
expected=max(original.RECIPES,key=lambda c:json.loads((base/c/'training-complete.json').read_text())['best_val_macro_f1'])
if expected!=lock['selected_by_development_val_only']:raise RuntimeError('Val-only winner changed after selection was fixed')
raw_predict=original.predict
raw_split=original.split_reports
context={}
def caching_predict(model,root,rows,labels,size,batch_size,device='cuda'):
 truth,logits=raw_predict(model,root,rows,labels,size,batch_size,device)
 if context:
  output,name=context['output'],context['name']
  identity={'weights_sha256':digest(output/'bundle/weights.pt'),'rows_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),'input_size':size,'labels':labels,'scope':'raw FP32 logits and targets from the same report-only forward pass; temperature applied offline'}
  identity_path=output/f'logits-{name}.identity.json'
  if identity_path.exists()and json.loads(identity_path.read_text())!=identity:raise RuntimeError('Existing raw logits identity differs')
  np.savez_compressed(output/f'logits-{name}.npz',targets=truth,logits=logits,paths=np.asarray([r['path']for r in rows]),labels=np.asarray(labels))
  identity_path.write_text(json.dumps(identity,indent=2),encoding='utf-8')
 return truth,logits
def caching_split(model,root,selected,labels,recipe,output,name,scope):
 context.update(output=output,name=name)
 try:return raw_split(model,root,selected,labels,recipe,output,name,scope)
 finally:context.clear()
original.predict=caching_predict
original.split_reports=caching_split
original.main()
