"""Freeze a visually reviewed unsupported-class stress set; source class IDs remain outside16 labels."""
from __future__ import annotations
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from ml.agrivision_ml.train import read_manifest
from ml.agrivision_ml.preprocessing.manifest import MANIFEST_FIELDS
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion/round2';OUT=BASE/'unsupported-stress'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def freeze():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Stress cohort is fixed; do not reselect after scores')
 fixed_paths=set();fixed_sha=set();identity={}
 for p in [BASE/'prepared/manifest.csv',BASE/'prepared/frozen-final779.csv',BASE/'challenge/manifest.csv']:
  identity[p.relative_to(ROOT).as_posix()]=sha(p)
  for r in read_manifest(p):fixed_paths.add(r['path']);fixed_sha.add(r['sha256'])
 labels=json.loads((BASE/'prepared/labels.json').read_text(encoding='utf-8'))['labels'];candidates=json.loads((OUT/'candidates.json').read_text(encoding='utf-8'))['images'];rows=[];held=[];seen=set()
 for r in candidates:
  assert r['label']not in labels and sha(DATA/r['path'])==r['sha256']
  if r['path']in fixed_paths or r['sha256']in fixed_sha or r['sha256']in seen:held.append({'id':r['id'],'reason':'path/SHA duplicate of development, final, challenge or earlier stress image'});continue
  seen.add(r['sha256']);rows.append({**r,'review':'keep after complete100-image contact sheet; green elongated Brinjal calyx confirmed at full size; no predictions consulted'})
 table(OUT/'manifest.csv',rows,MANIFEST_FIELDS)
 fields=['path','label','group','sha256','split','source','source_label','domain','root_variant','expected_supported','evidence_status','id','source_url','license','author','source_sha256','original_source_path','review']
 table(OUT/'sources.csv',rows,fields);read_manifest(OUT/'manifest.csv')
 report={'role':'unsupported common vegetables, same-background stress only; no fitting/selection/calibration','predictions_consulted':False,'data_root':'data','manifest_sha256':sha(OUT/'manifest.csv'),'sources_sha256':sha(OUT/'sources.csv'),'fixed_input_identities':identity,'photos':len(rows),'counts':dict(Counter(r['label']for r in rows)),'groups_per_label':{label:len({r['group']for r in rows if r['label']==label})for label in {r['label']for r in rows}},'all_labels_outside16':True,'label_semantics':{'potato':'author Potato and visually confirmed unprocessed tuber','onion':'author Onion and visually confirmed red/brown papery bulbs, not white-onion validation','garlic':'author Garlic and visually confirmed whole cream/white segmented bulbs','eggplant':'author Brinjal and visually confirmed purple/round green/long green Solanum fruit with calyx'},'held':held,'limitation':'100 angles per class repeat few physical specimens on familiar backgrounds; one unknown batch per class; false-accept rate is this stress cohort only, not open-world field accuracy. Do not pick architecture, thresholds or temperature using these scores.'}
 (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:report[k]for k in ['photos','counts','groups_per_label','manifest_sha256','sources_sha256','held']}),flush=True)
if __name__=='__main__':freeze()
