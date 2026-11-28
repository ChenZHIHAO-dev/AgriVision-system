"""Local two-thread CPU cost comparison; not cloud latency or accuracy evaluation."""
import csv,json,hashlib,sys,time,gc,platform
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
import ctypes
from ctypes import wintypes
class MemoryCounters(ctypes.Structure):
 _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t)for name in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]
def resident_bytes():
 counters=MemoryCounters();counters.cb=ctypes.sizeof(counters)
 current=ctypes.windll.kernel32.GetCurrentProcess;current.restype=wintypes.HANDLE
 query=ctypes.windll.psapi.GetProcessMemoryInfo;query.argtypes=[wintypes.HANDLE,ctypes.POINTER(MemoryCounters),wintypes.DWORD]
 if not query(current(),ctypes.byref(counters),counters.cb):raise ctypes.WinError()
 return counters.WorkingSetSize
from ml.agrivision_ml.inference import Predictor
base=Path('artifacts/experiments/crop-expansion/round2')
prepared=Path('data/crop-identification/expansion/round2/prepared')
rows=list(csv.DictReader((prepared/'manifest.csv').open(encoding='utf-8-sig')))
labels=list(json.loads((prepared/'labels.json').read_text(encoding='utf-8'))['labels'])
selected=[]
for label in labels:
 selected.extend(sorted((r for r in rows if r['label']==label and r['split']=='val'),key=lambda r:r['path'])[:2])
torch.set_num_threads(2);torch.set_num_interop_threads(1)
report={'scope':'warm serial decode+preprocess+network, local Windows CPU restricted to 2 torch threads; not the cloud 2-vCPU machine, not HTTP, not a quality estimate','platform':platform.platform(),'torch':torch.__version__,'threads':2,'selected_val_paths':[r['path']for r in selected],'candidates':{}}
for candidate in ['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']:
 bundle=base/candidate/'bundle'
 if not (base/candidate/'training-complete.json').exists():raise RuntimeError('Candidate not complete')
 before=time.perf_counter();predictor=Predictor(bundle,'cpu');load=time.perf_counter()-before
 for row in selected[:4]:predictor.predict(Path('data')/row['path'])
 samples=[];peak=0
 for row in selected:
  start=time.perf_counter();predictor.predict(Path('data')/row['path']);samples.append((time.perf_counter()-start)*1000)
  peak=max(peak,resident_bytes())
 report['candidates'][candidate]={'architecture':predictor.metadata['architecture'],'input_size':predictor.metadata['input_size'],'parameters':sum(p.numel()for p in predictor.model.parameters()),'weights_bytes':(bundle/'weights.pt').stat().st_size,'weights_sha256':hashlib.sha256((bundle/'weights.pt').read_bytes()).hexdigest(),'load_seconds':load,'warmup':4,'repeats':len(samples),'latency_ms':{'median':float(np.median(samples)),'p95':float(np.percentile(samples,95)),'minimum':min(samples),'maximum':max(samples)},'observed_process_rss_MiB':peak/1024**2,'rss_note':'Process RSS observed after each prediction; not an OS peak allocation counter; sequential process allocator reuse can inflate later candidates','samples_ms':samples}
 print(json.dumps({candidate:report['candidates'][candidate]['latency_ms']}),flush=True)
 del predictor;gc.collect()
(base/'cpu-two-thread-benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
