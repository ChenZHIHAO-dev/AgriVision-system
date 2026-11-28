"""Single final true-root cohort pass after A/B/C selection, calibration and main reports."""
import argparse,csv,gc,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from final_identity import assert_calibration_locked,assert_active_locked
from ml.agrivision_ml.model import build_model
base=Path('artifacts/experiments/crop-expansion/round2')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--sources',type=Path,required=True);args=parser.parse_args()
 if not(base/'comparison.json').exists():raise RuntimeError('Main fixed-candidate reports must complete first')
 selected=assert_calibration_locked(base)['selected_by_development_val_only'];assert_active_locked(base)
 lock=read(base/'root-v2-cohort-lock.json')
 for option,path in [('manifest',args.manifest),('sources',args.sources)]:
  if path.resolve()!=Path(lock[option]).resolve()or digest(path)!=lock[option+'_sha256']:raise RuntimeError('Different true-root final cohort supplied')
 spec=importlib.util.spec_from_file_location('root_report_shared',base/'run_finetune.py');shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
 source={r['path']:r for r in rows(args.sources)}
 samples=[{**source.get(r['path'],{}),**r}for r in rows(args.manifest)]
 if {r['label']for r in samples}!={'carrot','radish'}or any(r.get('domain')!='root'for r in samples):raise ValueError('True-root cohort needs both crop labels and root domain only')
 if any(sum(r['label']==label for r in samples)<20 for label in ['carrot','radish']):raise ValueError('True-root cohort needs>=20 photographs per crop')
 main_lock=read(base/'final-cohorts-lock.json')
 existing=[]
 for name in ['--manifest','--frozen','--challenge']:existing+=rows(main_lock['report_arguments'][name])
 shared.assert_isolated(existing,samples)
 config=read('data/crop-identification/expansion/round2/prepared/labels.json');labels=list(config['labels'])
 torch.set_num_threads(4);summary={'scope':'new Commons true-root cohort fixed before any model predictions; separate from plant801 and old root10. No model or threshold selection; not a domestic field guarantee.','selected_before_root_v2':selected,'identity':lock,'candidates':{}}
 raw_predict=shared.predict;current={}
 def capture(model,root,records,classes,size,batch_size,device='cuda'):
  target,logits=raw_predict(model,root,records,classes,size,batch_size,device)
  output=current['output'];np.savez_compressed(output/'logits-root-challenge-v2.npz',targets=target,logits=logits,paths=np.asarray([r['path']for r in records]),labels=np.asarray(classes))
  dump(output/'logits-root-challenge-v2.identity.json',{'weights_sha256':digest(output/'bundle/weights.pt'),'rows_sha256':hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),'manifest_sha256':lock['manifest_sha256'],'sources_sha256':lock['sources_sha256']})
  return target,logits
 shared.predict=capture
 for candidate in ['dinov2-retain-ft','convnext-retain-ft','dinov2-padded-retain-ft']:
  output=base/candidate;metadata=read(output/'bundle/metadata.json')
  if metadata['labels']!=labels:raise ValueError('Candidate label identity differs')
  recipe={'architecture':metadata['architecture'],'input_size':metadata['input_size'],'batch_size':12 if metadata['architecture']=='convnext_tiny'else 8}
  model=build_model(recipe['architecture'],len(labels),False,input_size=recipe['input_size']);model.load_state_dict(torch.load(output/'bundle/weights.pt',map_location='cpu',weights_only=True));model=model.cuda().eval();current['output']=output
  result=shared.split_reports(model,Path('data'),samples,labels,recipe,output,'root-challenge-v2',summary['scope'])
  summary['candidates'][candidate]=result
  print(json.dumps({'candidate':candidate,'root_accuracy':result['accuracy'],'root_present_macro_f1':result['present_class_macro_f1']}),flush=True)
  del model;gc.collect();torch.cuda.empty_cache()
 dump(base/'root-v2-comparison.json',summary)
 if selected!=assert_calibration_locked(base)['selected_by_development_val_only']:raise RuntimeError('Selection changed after root final')
if __name__=='__main__':main()
