"""Freeze a reviewed, source-held-out challenge without consulting predictions or changing training."""
from __future__ import annotations
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from ml.agrivision_ml.train import read_manifest
from ml.agrivision_ml.preprocessing.images import fingerprint
from ml.agrivision_ml.preprocessing.groups import group_duplicate_photos,group_capture_batches
from ml.agrivision_ml.preprocessing.manifest import manifest_rows,MANIFEST_FIELDS
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion/round2';OUT=BASE/'challenge'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def freeze():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Challenge is frozen; preserve this identity and every later result')
 identity={str(p.relative_to(ROOT)):sha(p)for p in [BASE/'prepared/manifest.csv',BASE/'prepared/sources.csv',BASE/'prepared/labels.json',BASE/'prepared/frozen-final779.csv']}
 candidates=json.loads((OUT/'candidates.json').read_text(encoding='utf-8'));decisions={r['id']:r for r in csv.DictReader((OUT/'visual-decisions.csv').open(encoding='utf-8-sig'))}
 fixed=[]
 for manifest in [BASE/'prepared/manifest.csv',BASE/'prepared/frozen-final779.csv']:
  for row in read_manifest(manifest):
   digest,dhash=fingerprint(DATA/row['path']);assert digest==row['sha256'];fixed.append({**row,'dhash':dhash,'fixed':True})
 new=[];lookup={};held=[]
 for row in candidates['images']:
  if decisions.get(row['id'],{}).get('decision')!='keep':held.append({'id':row['id'],'reason':decisions.get(row['id'],{}).get('reason','review missing')});continue
  digest,dhash=fingerprint(DATA/row['path']);assert digest==row['sha256'];new.append({**row,'dhash':dhash});lookup[row['path']]=row
 clusters=[]
 for cluster in group_duplicate_photos(fixed+new):
  additions=[r for r in cluster if not r.get('fixed')]
  if any(r.get('fixed')for r in cluster)or len({r['label']for r in cluster})>1:held.extend({'id':r['id'],'path':r['path'],'reason':'exact/near duplicate links fixed development/final data or conflicting new label'}for r in additions)
  elif additions:clusters.append(additions)
 groups={r['path']:r['group']for r in new};merged=group_capture_batches(clusters,groups);manifest=manifest_rows((c,'test')for c in merged)
 sources=[]
 for row in manifest:
  source=lookup[row['path']]
  if source['source']=='pixelcroprobot-v1':source={**source,'domain':'plant','root_variant':'not_established_from_plant_frame'}
  sources.append({**source,**row,'original_source_group':source['group'],'qc_reason':decisions[source['id']]['reason']})
 table(OUT/'manifest.csv',manifest,MANIFEST_FIELDS)
 fields=['path','label','group','sha256','split','source','domain','root_variant','evidence_status','id','source_url','license','author','source_sha256','original_source_path','original_source_group','source_member','annotation_box','annotation_stage','qc_reason']
 table(OUT/'sources.csv',sources,fields)
 assert all(sha(ROOT/path)==digest for path,digest in identity.items());read_manifest(OUT/'manifest.csv')
 report={'role':'new_source_challenge_and_root_smoke_not_selection','prediction_consulted':False,'data_root':'data','manifest_sha256':sha(OUT/'manifest.csv'),'sources_sha256':sha(OUT/'sources.csv'),'frozen_development_identity':identity,'source_label_counts':dict(Counter(r['source']+'|'+r['label']for r in sources)),'domain_counts':dict(Counter(r['source']+'|'+r['domain']for r in sources)),'root_variant_counts':dict(Counter(r['root_variant']for r in sources)),'source_groups':{source:len({r['group']for r in sources if r['source']==source})for source in {r['source']for r in sources}},'photos':len(manifest),'candidate_photos_before_visual':len(candidates['images']),'excluded_without_prediction':held,'excluded_by_author_target_rule':candidates['held_before_prediction'],'visual_decisions_sha256':sha(OUT/'visual-decisions.csv'),'limitation':'photos are not independent plants; entire PixelCrop greenhouse provider and AgroWinter field provider are held out, same-plant/multi-angle correlations remain; Commons roots are small smoke only; author growth-stage root is not treated as a root-only view or white-root label; no Henan field guarantee'}
 (OUT/'manifest.report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:report[k]for k in ['photos','source_label_counts','domain_counts','root_variant_counts','manifest_sha256','sources_sha256']},ensure_ascii=True),flush=True)
if __name__=='__main__':freeze()
