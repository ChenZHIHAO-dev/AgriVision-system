"""Run all final reports sequentially after every source/data/weight/calibration lock."""
from pathlib import Path
import subprocess,sys,json,time
base=Path('artifacts/experiments/crop-expansion/round2');data=Path('data/crop-identification/expansion/round2');prepared=data/'prepared'
commands=[
 ('main-final',[str(base/'report_three.py'),'report','--data-root','data','--manifest',str(prepared/'manifest.csv'),'--labels',str(prepared/'labels.json'),'--sources',str(prepared/'sources.csv'),'--frozen',str(prepared/'frozen-final779.csv'),'--challenge',str(data/'challenge/manifest.csv'),'--challenge-sources',str(data/'challenge/sources.csv')]),
 ('root-v2',[str(base/'root_v2_report.py'),'--manifest',str(data/'root-challenge-v2/manifest.csv'),'--sources',str(data/'root-challenge-v2/sources.csv')]),
 ('unsupported-stress',[str(base/'stress_report.py'),'--manifest',str(data/'unsupported-stress/manifest.csv'),'--sources',str(data/'unsupported-stress/sources.csv')]),
 ('frozen16-source-baseline',[str(base/'source_baseline.py')]),
 ('fixed-gate-selective',[str(base/'selective_report.py')]),
 ('validated-summary',[str(base/'summarize_results.py'),'--challenge-sources',str(data/'challenge/sources.csv'),'--root-v2-sources',str(data/'root-challenge-v2/sources.csv')]),
]
receipts=[]
for name,args in commands:
 command=[sys.executable,'-u',*args];start=time.time();print(json.dumps({'starting':name}),flush=True)
 with(base/('final-'+name+'.log')).open('w',encoding='utf-8')as stream:result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
 receipt={'stage':name,'command':command,'started_unix':start,'seconds':time.time()-start,'exit_code':result.returncode};receipts.append(receipt)
 (base/'final-queue-execution.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)
 if result.returncode:sys.exit(result.returncode)
print('ALL_FINAL_REPORTS_COMPLETE_NO_MODEL_ACTIVATION',flush=True)
