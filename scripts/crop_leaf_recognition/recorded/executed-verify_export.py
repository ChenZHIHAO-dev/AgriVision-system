"""Check a locked crop-leaf export on validation images only, using the shared CPU Predictor."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ml.agrivision_ml.inference import Predictor
from scripts.crop_leaf_recognition.train import ROOT,inputs

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(output):
 output=output.resolve();selection=json.loads((output/'selection-before-final.json').read_text(encoding='utf8'));chosen=selection['selected'];bundle=ROOT/chosen['bundle'];assert sha(bundle/'weights.pt')==chosen['weights_sha256'];torch.set_num_threads(4);start=time.perf_counter();p=Predictor(bundle,'cpu');load_seconds=time.perf_counter()-start;_,val,labels=inputs();features=np.load(output/'features.npz')['val_x'];head=p.model.head;expected=torch.softmax((torch.tensor(features)@head.weight.detach().T+head.bias.detach())/p.metadata['temperature'],1).numpy()
 selected=[]
 for label in ['radish','tomato','cucumber','carrot','maize','peanut','wheat']:selected.extend([i for i,r in enumerate(val)if r['label']==label and r['pool']=='new_leaf'][:2])
 results=[];latencies=[]
 for i in selected:
  start=time.perf_counter();actual=p.predict(ROOT/val[i]['path']);latencies.append(time.perf_counter()-start);indices=np.argsort(-expected[i])[:3];order=[labels[j]for j in indices];delta=max(abs(row['score']-float(expected[i,j]))for row,j in zip(actual,indices));results.append({'path':val[i]['path'],'domain':val[i]['domain'],'crop':val[i]['label'],'top3_match':order==[r['id']for r in actual],'maximum_score_delta':delta,'candidates':actual})
 report={'scope':'14validation-only images, two/new crop; no final/challenge prediction','weights_sha256':sha(bundle/'weights.pt'),'metadata_sha256':sha(bundle/'metadata.json'),'top3_all_match':all(r['top3_match']for r in results),'maximum_score_delta':max(r['maximum_score_delta']for r in results),'load_seconds':load_seconds,'local_cpu_threads':4,'predict_p50_seconds':float(np.percentile(latencies,50)),'predict_p95_seconds':float(np.percentile(latencies,95)),'receipts':results};(output/'export-validation-only.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v for k,v in report.items()if k!='receipts'}))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
