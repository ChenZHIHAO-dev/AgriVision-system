import json, subprocess, sys, time
from pathlib import Path
base=Path('artifacts/experiments/crop-expansion/round2')
prepared=Path('data/crop-identification/expansion/round2/prepared')
common=['--data-root','data','--manifest',str(prepared/'manifest.csv'),'--labels',str(prepared/'labels.json'),'--sources',str(prepared/'sources.csv'),'--frozen',str(prepared/'frozen-final779.csv')]
receipt=[]
for candidate in ['dinov2-retain-ft','convnext-retain-ft']:
 command=[sys.executable,'-u',str(base/'run_finetune.py'),'train','--candidate',candidate,*common]
 started=time.time()
 print(json.dumps({'starting':candidate,'log':str(base/(candidate+'.log'))}),flush=True)
 with (base/(candidate+'.log')).open('w',encoding='utf-8') as stream:
  result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
 receipt.append({'candidate':candidate,'command':command,'started_unix':started,'seconds':time.time()-started,'exit_code':result.returncode})
 (base/'queue-execution.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 print(json.dumps(receipt[-1]),flush=True)
 if result.returncode:sys.exit(result.returncode)
print('BOTH_CANDIDATES_TRAINED_FINAL_NOT_EVALUATED',flush=True)
