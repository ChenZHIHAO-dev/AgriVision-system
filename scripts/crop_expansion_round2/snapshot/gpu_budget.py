import gc,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from ml.agrivision_ml.model import build_model
torch.set_num_threads(4)
torch.manual_seed(42)
results=[]
for arch,size,batch,bundle in [('dinov2_vitb14_reg4',224,8,'artifacts/models/crop-identification'),('convnext_tiny',320,12,'artifacts/experiments/crop-identification-finetune/convnext_tiny/fold-1/bundle')]:
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 model=build_model(arch,14,False,input_size=size).cuda()
 model.load_state_dict(torch.load(Path(bundle)/'weights.pt',map_location='cpu',weights_only=True))
 model.train();opt=torch.optim.AdamW(model.parameters(),lr=1e-5)
 x=torch.randn(batch,3,size,size,device='cuda');y=torch.arange(batch,device='cuda')%14
 times=[]
 for i in range(5):
  torch.cuda.synchronize();t=time.perf_counter();opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss=torch.nn.functional.cross_entropy(model(x),y)
  loss.backward();opt.step();torch.cuda.synchronize();times.append(time.perf_counter()-t)
 result={'architecture':arch,'size':size,'batch':batch,'iteration_seconds':times,'steady_seconds_per_image':sum(times[2:])/3/batch,'peak_gpu_MiB':torch.cuda.max_memory_allocated()/1024**2,'note':'synthetic full-backbone BF16 updates; not a quality metric; no dataset images used'}
 print(json.dumps(result),flush=True);results.append(result)
 del model,opt,x,y;gc.collect();torch.cuda.empty_cache()
Path('artifacts/experiments/crop-expansion/round2/gpu-budget.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
