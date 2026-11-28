"""Freeze A/B/C val-only selection, then calibrate only on that same development val."""
from pathlib import Path
import json,sys,time,hashlib
sys.path.insert(0,str(Path.cwd()))
from ml.agrivision_ml.calibrate import calibrate
base=Path('artifacts/experiments/crop-expansion/round2')
prepared=Path('data/crop-identification/expansion/round2/prepared')
candidates=['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if not all((base/c/'training-complete.json').exists()for c in candidates):raise RuntimeError('All three training jobs must be complete before calibration')
policy=json.loads((base/'calibration-policy.json').read_text(encoding='utf-8'))
if digest(policy['calibration_code'])!=policy['calibration_code_sha256']:raise RuntimeError('Frozen calibration implementation changed')
selected=max(candidates,key=lambda c:json.loads((base/c/'training-complete.json').read_text())['best_val_macro_f1'])
selection={'selected_by_development_val_only':selected,'candidate_sha256':{c:digest(base/c/'bundle/weights.pt')for c in candidates},'val_macro_f1':{c:json.loads((base/c/'training-complete.json').read_text())['best_val_macro_f1']for c in candidates},'manifest_sha256':digest(prepared/'manifest.csv'),'calibration_policy_sha256':digest(base/'calibration-policy.json'),'note':'Recorded before val calibration and before any779/challenge predictions. No test-driven reselection.'}
lock=base/'selection-lock-before-calibration.json'
if lock.exists():
 if json.loads(lock.read_text())!=selection:raise RuntimeError('Fixed selection identity differs')
else:lock.write_text(json.dumps(selection,indent=2),encoding='utf-8')
print(json.dumps(selection),flush=True)
receipts={}
for candidate in candidates:
 bundle=base/candidate/'bundle';receipt=base/candidate/'val-calibration-receipt.json'
 if receipt.exists():
  cached=json.loads(receipt.read_text())
  if cached['weights_sha256']!=digest(bundle/'weights.pt')or cached['metadata_after_sha256']!=digest(bundle/'metadata.json'):raise RuntimeError('Calibrated model identity changed')
  receipts[candidate]=cached;continue
 before=digest(bundle/'metadata.json');weights=digest(bundle/'weights.pt');start=time.perf_counter()
 result=calibrate(bundle,Path('data'),prepared/'manifest.csv','cuda')
 if digest(bundle/'weights.pt')!=weights:raise RuntimeError('Calibration changed network weights')
 record={'candidate':candidate,'calibration_policy_sha256':digest(base/'calibration-policy.json'),'metadata_before_sha256':before,'metadata_after_sha256':digest(bundle/'metadata.json'),'weights_sha256':weights,'seconds':time.perf_counter()-start,'report':result,'779_or_challenge_used':False}
 receipt.write_text(json.dumps(record,indent=2),encoding='utf-8');receipts[candidate]=record
 print(json.dumps({'candidate':candidate,**result}),flush=True)
(base/'val-calibration-complete.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8')
