"""Verify radish export on validation images only; never rerun the held-out test."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from ml.agrivision_ml.inference import Predictor
from ml.agrivision_ml.train import read_manifest
ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(output):
 torch.set_num_threads(4);bundle=output/'bundle';lock=json.loads((output/'selection-before-test-lock.json').read_text(encoding='utf8'));meta=json.loads((bundle/'metadata.json').read_text(encoding='utf8'))
 assert sha(bundle/'weights.pt')==lock['weights_sha256']and sha(bundle/'metadata.json')==lock['metadata_sha256']
 rows=[r for r in read_manifest(ROOT/'data/radish/prepared/manifest.csv')if r['split']=='val'];assert sha(ROOT/'data/radish/prepared/manifest.csv')==lock['inputs']['manifest']
 started=time.perf_counter();predictor=Predictor(bundle,'cpu');load=time.perf_counter()-started
 data=np.load(output/(meta['architecture']+'-development-features.npz'));features=data['val_x'];head=predictor.model.classifier[-1];raw=features@head.weight.detach().numpy().T+head.bias.detach().numpy();expected=torch.softmax(torch.tensor(raw)/meta['temperature'],1).numpy()
 selected=[]
 for label in meta['labels']:selected.extend([i for i,r in enumerate(rows)if r['label']==label][:3])
 receipts=[];latency=[]
 for i in selected:
  started=time.perf_counter();candidates=predictor.predict(ROOT/rows[i]['path']);latency.append(time.perf_counter()-started)
  expected_indices=np.argsort(-expected[i])[:3];assert[c['id']for c in candidates]==[meta['labels'][j]for j in expected_indices]
  delta=max(abs(c['score']-float(expected[i,j]))for c,j in zip(candidates,expected_indices))
  receipts.append({'path':rows[i]['path'],'true_label':rows[i]['label'],'scope':'validation_only','candidates':candidates,'maximum_score_delta_vs_gpu_feature_head':delta})
 report={'weights_sha256':sha(bundle/'weights.pt'),'metadata_sha256':sha(bundle/'metadata.json'),'validation_only':True,'images':len(receipts),'top3_order_matches':True,'strict_2e_5_score_tolerance_pass':max(r['maximum_score_delta_vs_gpu_feature_head']for r in receipts)<2e-5,'maximum_score_delta':max(r['maximum_score_delta_vs_gpu_feature_head']for r in receipts),'cpu_threads':4,'load_seconds':load,'predict_p50_seconds':float(np.percentile(latency,50)),'predict_p95_seconds':float(np.percentile(latency,95)),'measure_scope':'local CPU smoke including JPEG decode; not cloud latency or quality evaluation','bundle_bytes':sum(p.stat().st_size for p in bundle.iterdir()if p.is_file()),'receipts':receipts}
 (output/'export-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v for k,v in report.items()if k!='receipts'}))
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);verify(parser.parse_args().output)
