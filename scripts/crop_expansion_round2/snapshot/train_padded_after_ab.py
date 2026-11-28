"""Start the approved C ablation only after both original GPU jobs are complete."""
import json,subprocess,sys,time,hashlib
from pathlib import Path
base=Path('artifacts/experiments/crop-expansion/round2')
prepared=Path('data/crop-identification/expansion/round2/prepared')
script=base/'run_padded_finetune.py'
script_hash=hashlib.sha256(script.read_bytes()).hexdigest()
started=time.time()
print('Waiting for original DINO and ConvNeXt completion flags; no GPU allocated by this supervisor.',flush=True)
while not all((base/c/'training-complete.json').exists()for c in ['dinov2-retain-ft','convnext-retain-ft']):
 receipt=base/'queue-execution.json'
 if receipt.exists()and any(r['exit_code']for r in json.loads(receipt.read_text())):raise RuntimeError('Original queue failed; C not started')
 if time.time()-started>5400:raise TimeoutError('Original jobs did not finish; C not started')
 time.sleep(5)
if hashlib.sha256(script.read_bytes()).hexdigest()!=script_hash:raise RuntimeError('Frozen C runner identity changed while waiting')
common=['--data-root','data','--manifest',str(prepared/'manifest.csv'),'--labels',str(prepared/'labels.json'),'--sources',str(prepared/'sources.csv'),'--frozen',str(prepared/'frozen-final779.csv')]
command=[sys.executable,'-u',str(script),'train','--candidate','dinov2-padded-retain-ft',*common]
print('Starting C padded-distillation ablation; original two jobs complete.',flush=True)
start=time.time()
with(base/'dinov2-padded-retain-ft.log').open('w',encoding='utf-8')as stream:result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
receipt={'candidate':'dinov2-padded-retain-ft','command':command,'started_unix':start,'seconds':time.time()-start,'exit_code':result.returncode,'runner_sha256':script_hash}
(base/'padded-queue-execution.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt),flush=True)
sys.exit(result.returncode)
