"""Stage the verbatim historical runtime and verify external inputs; never overwrite differences."""
from pathlib import Path
import argparse,hashlib,json,os,shutil
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-inputs',action='store_true');args=parser.parse_args()
 os.chdir(ROOT)
 index=json.loads((HERE/'source-manifest.json').read_text(encoding='utf-8'));destination=ROOT/'artifacts/experiments/crop-expansion/round2';destination.mkdir(parents=True,exist_ok=True)
 for record in index['files']:
  source=HERE/record['snapshot']
  if digest(source)!=record['sha256']:raise RuntimeError('Tracked source snapshot changed: '+str(source))
  if not record['stage_default']:continue
  target=destination/record['runtime_name']
  if not target.resolve().is_relative_to(destination.resolve()):raise RuntimeError('Runtime name escaped experiment directory')
  if target.exists():
   if digest(target)!=record['sha256']:raise RuntimeError('Existing runtime differs; will not overwrite: '+str(target))
  else:shutil.copy2(source,target)
 if args.check_inputs:
  protocol=json.loads((HERE/'recorded-protocol.json').read_text(encoding='utf-8'))
  for path,expected in {**protocol['input_files'],**protocol['training_shared_code']}.items():
   if digest(path)!=expected:raise RuntimeError('Recorded input/shared code differs: '+path)
 print('Verbatim snapshots verified/staged; no training, evaluation, threshold change or deployment performed.')
if __name__=='__main__':main()
