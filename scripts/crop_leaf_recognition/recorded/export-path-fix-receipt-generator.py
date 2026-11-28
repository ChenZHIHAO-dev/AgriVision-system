from pathlib import Path
p=Path('scripts/crop_leaf_recognition/train.py');s=p.read_text(encoding='utf8');s=s.replace("bundle.relative_to(ROOT).as_posix()", "bundle.resolve().relative_to(ROOT).as_posix()")
s=s.replace("def run(args):", """def resume_head(output):
 paths=[output/'features.npz',output/'features.json',output/'baseline-validation.json',output/'head/bundle/weights.pt',output/'head/bundle/metadata.json',output/'head/best-validation-logits.npz']
 if not all(p.is_file()for p in paths)or(output/'tail-training.json').exists()or(output/'training-complete.json').exists():raise RuntimeError('Resume is only for completed head export before any tail training')
 metadata=json.loads((output/'head/bundle/metadata.json').read_text(encoding='utf8'));assert sha(output/'head/bundle/weights.pt')==metadata['weights_sha256']
 baseline=json.loads((output/'baseline-validation.json').read_text(encoding='utf8'));receipt={'candidate':'head','bundle':(output/'head/bundle').resolve().relative_to(ROOT).as_posix(),'weights_sha256':sha(output/'head/bundle/weights.pt'),'metadata_sha256':sha(output/'head/bundle/metadata.json'),'validation':metadata['validation'],'calibration':metadata['calibration']}
 write(output/'head-training.json',{'restored_completed_export':True,'receipt':receipt,'preserved_head_stage_files':{p.name:sha(p)for p in paths}});return receipt,baseline

def run(args):""")
s=s.replace("if(output/'recipe-lock.json').exists():raise FileExistsError('Experiment already locked; no silent restart/overwrite')", "if(output/'recipe-lock.json').exists()and not args.resume_after_export_path_fix:raise FileExistsError('Experiment already locked; no silent restart/overwrite')")
old="write(output/'recipe-lock.json',lock);start=time.time();head,baseline=head_training(output,train,val,labels);tail=tail_training(output,train,val,labels,baseline);"
new="""start=time.time()
 if args.resume_after_export_path_fix:
  original=json.loads((output/'recipe-lock.json').read_text(encoding='utf8'))
  for key in ['plan','manifest','sources','labels','teacher_weights','teacher_metadata','torch','GPU']:assert original[key]==lock[key]
  head,baseline=resume_head(output);write(output/'execution-amendment-export-path.json',{'reason':'Head export completed, then receipt failed because relative path was compared to absolute ROOT. Only path serialization resolved; explicit resume skips existing feature/head stages.','original_runner_sha256':original['runner'],'fixed_runner_sha256':lock['runner'],'original_recipe_lock_sha256':sha(output/'recipe-lock.json'),'head_receipt':head,'head_features_recomputed':False,'head_retrained':False,'test_or_challenge_predictions_seen':False})
 else:
  write(output/'recipe-lock.json',lock);head,baseline=head_training(output,train,val,labels)
 tail=tail_training(output,train,val,labels,baseline);"""
assert old in s;s=s.replace(old,new)
s=s.replace("p.add_argument('--output',type=Path,required=True);run", "p.add_argument('--output',type=Path,required=True);p.add_argument('--resume-after-export-path-fix',action='store_true');run")
p.write_text(s,encoding='utf8')
