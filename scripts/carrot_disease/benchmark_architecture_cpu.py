"""TRAIN-only local CPU cost; new head initialization is not a disease quality test."""
import argparse,ctypes,importlib,json,platform,time
from ctypes import wintypes
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
class Counters(ctypes.Structure):
 _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t)for name in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage']]
def memory():
 c=Counters();c.cb=ctypes.sizeof(c);current=ctypes.windll.kernel32.GetCurrentProcess;current.restype=wintypes.HANDLE;query=ctypes.windll.psapi.GetProcessMemoryInfo;query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
 if not query(current(),ctypes.byref(c),c.cb):raise ctypes.WinError()
 return {'resident_bytes':c.WorkingSetSize,'process_peak_resident_bytes':c.PeakWorkingSetSize,'private_bytes':c.PrivateUsage}
def main():
 parser=argparse.ArgumentParser();parser.add_argument('candidate',choices=['mobilenet','resnet50-v2']);parser.add_argument('--background-training-active',action='store_true');args=parser.parse_args();module=importlib.import_module('train_optima_detector'if args.candidate=='mobilenet'else'train_optima_resnet_detector');torch.set_num_threads(2);torch.set_num_interop_threads(1);m=module.model().eval();row=next(r for r in json.loads((module.PREPARED/'manifest.json').read_text())if r['split']=='train');times=[]
 with torch.inference_mode():
  for i in range(5):
   began=time.perf_counter()
   with Image.open(module.ROOT/'data'/row['path'])as source:im=to_tensor(source.convert('RGB'))
   output=m([im]);del output;times.append(time.perf_counter()-began)
 report={'scope':'Local Windows2-thread CPU decode+preprocess+network cost, single TRAIN frame, official pretrained architecture with new2-class head. Predictions discarded; not disease quality, selected final weights, Linux cloud latency, service coexistence peak, or a production benchmark.','architecture':module.RECIPE['architecture'],'input_min':module.RECIPE['min_size'],'input_max':module.RECIPE['max_size'],'threads':2,'background_training_active':args.background_training_active,'platform':platform.platform(),'train_image_id':row['id'],'warmup_passes':2,'seconds':times,'median_last3_seconds':float(np.median(times[2:])),**memory()};(module.OUT/'architecture-cpu-local.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
