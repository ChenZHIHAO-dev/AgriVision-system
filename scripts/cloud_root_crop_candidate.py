"""Temporary loopback-only API for measuring a development crop candidate.
Not imported by the production API; launch/stop own only this script's process.
"""
import argparse,hashlib,json,os,signal,subprocess,sys,time
from io import BytesIO
from pathlib import Path


def rss():
 values={}
 for line in Path('/proc/self/status').read_text().splitlines():
  if line.startswith(('VmRSS:','VmHWM:')):
   key,value,*_=line.split();values[key[:-1]+'_KiB']=int(value)
 return values


def serve(base,repo,port):
 sys.path.insert(0,str(repo))
 import numpy as np
 import torch
 import uvicorn
 from fastapi import FastAPI,File,HTTPException,UploadFile
 from ml.agrivision_ml.inference import Predictor
 torch.set_num_threads(2)
 started=time.perf_counter();predictor=Predictor(base/'bundle','cpu');load=time.perf_counter()-started
 metadata=predictor.metadata
 if not metadata.get('development_only')or metadata.get('field_verified'):raise ValueError('Only an unaccepted development candidate is allowed')
 weight_hash=hashlib.sha256()
 with(base/'bundle/weights.pt').open('rb')as weights:
  for chunk in iter(lambda:weights.read(1024*1024),b''):weight_hash.update(chunk)
 weights_sha256=weight_hash.hexdigest()
 if metadata.get('weights_sha256')and metadata['weights_sha256']!=weights_sha256:raise ValueError('Declared candidate weights identity differs')
 samples=json.loads((base/'samples.json').read_text())
 app=FastAPI(title='Isolated root crop candidate measurement')
 @app.get('/health')
 def health():return {'scope':'temporary_development_candidate','pid':os.getpid(),'labels':len(predictor.labels),'development_only':True,'field_verified':False,'load_seconds':load,'weights_sha256':weights_sha256,**rss()}
 @app.post('/predict')
 def predict(photo:UploadFile=File(...)):
  content=photo.file.read(16*1024*1024+1)
  if len(content)>16*1024*1024:raise HTTPException(413,'Image too large')
  started=time.perf_counter()
  try:result=predictor.predict(BytesIO(content))
  except (ValueError,OSError):raise HTTPException(400,'Unreadable image')
  return {'scope':'temporary_development_candidate','accepted_as_production':False,'field_verified':False,'candidates':result,'inference_ms':(time.perf_counter()-started)*1000,**rss()}
 @app.get('/benchmark')
 def benchmark():
  for i in range(4):predictor.predict(base/'samples'/samples[i%len(samples)]['file'])
  times=[]
  for i in range(32):
   started=time.perf_counter();predictor.predict(base/'samples'/samples[i%len(samples)]['file']);times.append((time.perf_counter()-started)*1000)
  result={'scope':'warm serial decode/preprocess/forward; excludes HTTP and model load','threads':2,'repeats':32,'warmup':4,'load_seconds':load,'latency_ms':{'p50':float(np.median(times)),'p95':float(np.percentile(times,95))},'samples_ms':times,**rss()}
  (base/'cloud-cpu-benchmark.json').write_text(json.dumps(result,indent=2)+'\n');return result
 uvicorn.run(app,host='127.0.0.1',port=port,workers=1,log_level='warning')


def launch(base,repo,port):
 if (base/'candidate.pid').exists():raise RuntimeError('PID file exists; inspect/stop the previous candidate before launching')
 with(base/'candidate-server.log').open('ab')as log:
  child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'serve','--base',str(base),'--repo',str(repo),'--port',str(port)],cwd=repo,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (base/'candidate.pid').write_text(str(child.pid));print(json.dumps({'pid':child.pid,'listen':'127.0.0.1:'+str(port)}))


def stop(base):
 pidfile=base/'candidate.pid'
 if not pidfile.exists():print(json.dumps({'stopped':True,'already_absent':True}));return
 pid=int(pidfile.read_text());cmdline=Path(f'/proc/{pid}/cmdline')
 if cmdline.exists():
  command=cmdline.read_bytes()
  if str(Path(__file__).resolve()).encode()not in command or str(base).encode()not in command or b'serve'not in command:raise RuntimeError('PID identity differs; refusing to signal it')
  os.kill(pid,signal.SIGTERM)
  for _ in range(50):
   if not cmdline.exists()or not cmdline.read_bytes():break
   time.sleep(.1)
  else:raise RuntimeError('Candidate has not exited; leave PID for review')
 pidfile.unlink();print(json.dumps({'stopped':True,'pid':pid}))


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['serve','launch','stop']);p.add_argument('--base',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path('/opt/agrivision'));p.add_argument('--port',type=int,default=8096);args=p.parse_args()
 if not 1024<=args.port<=65535:p.error('Use an unprivileged temporary loopback port')
 if args.action=='serve':serve(args.base,args.repo,args.port)
 elif args.action=='launch':launch(args.base,args.repo,args.port)
 else:stop(args.base)
