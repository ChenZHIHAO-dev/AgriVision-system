"""Build a 16-class candidate manifest while preserving the old 14-class image paths/splits.
New images get one work JPEG each; old images are referenced in place under the shared data root.
"""
from __future__ import annotations
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from ml.agrivision_ml.preprocessing.images import decode_rgb,write_work_jpeg,fingerprint
from ml.agrivision_ml.preprocessing.groups import group_duplicate_photos,group_capture_batches
from ml.agrivision_ml.preprocessing.manifest import manifest_rows,MANIFEST_FIELDS
from ml.agrivision_ml.preprocessing.splits import split_capture_groups
from ml.agrivision_ml.train import read_manifest
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/crop-identification/expansion';OUT=BASE/'prepared';OLD=ROOT/'data/crop-identification/prepared'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def table(path,rows,fields):
 with path.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def prepare():
 if (OUT/'manifest.report.json').exists():raise FileExistsError('Expansion prepared exists; do not overwrite fixed candidate splits')
 collection=json.loads((BASE/'review/collection.json').read_text(encoding='utf-8'))
 frozen={name:digest(OLD/name) for name in ['manifest.csv','labels.json','sources.csv']}
 old=read_manifest(OLD/'manifest.csv');labels=json.loads((OLD/'labels.json').read_text(encoding='utf-8'));labels['labels'].update({'carrot':'胡萝卜','radish':'萝卜（含白萝卜）'})
 source_rows=list(collection['images'])
 decisions={}
 review=BASE/'review/decisions.csv'
 if review.exists():decisions={row['id']:row for row in csv.DictReader(review.open(encoding='utf-8-sig'))}
 # Frozen 606-image source is reused by path, not copied as another raw source.
 leaf=ROOT/'data/crop-identification/sources/expansion-audit-20261127/vegetable-leaves-606'
 for row in json.loads((leaf/'review.json').read_text(encoding='utf-8')) if (leaf/'review.json').exists() else []:
  if row['source_label']!='radish leaves':continue
  source_rows.append({'id':'leaf606-'+row['sha256'][:20],'label':'radish','source':'mendeley-leaves606-v1','source_label':'radish leaves','path':str((leaf/row['path']).relative_to(ROOT)),'group':'leaves606:radish:unknown-capture-batch','license':'https://creativecommons.org/licenses/by/4.0/','author':'Gohona; Mimi; Islam','source_url':'https://data.mendeley.com/datasets/9c7crxrvmf/1','organ':'detached_leaf','review':'source_labels_external_candidate'})
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True);save(OUT/'collection.snapshot.json',collection);new=[];provenance={};invalid=[]
 for source in source_rows:
  if decisions.get(source['id'],{}).get('decision')=='drop':continue
  original=ROOT/source['path'];target=OUT/'images'/source['label']/(digest(original)+'.jpg')
  try:
   if not target.exists():
    with decode_rgb(original.read_bytes(),review_formats=True)as im:write_work_jpeg(im,target)
   sha,dhash=fingerprint(target)
  except Exception as exc:invalid.append({'id':source['id'],'error':str(exc)});continue
  row={'path':target.relative_to(ROOT/'data').as_posix(),'label':source['label'],'sha256':sha,'dhash':dhash,'source':source['source'],'source_group':source['group'],'id':source['id']}
  new.append(row);provenance[row['path']]={**source,'source_group':source['group'],'work_path':row['path'],'source_sha256':digest(original)}
 old_fingerprints=[]
 for r in old:
  p=OLD/'images'/r['path'];sha,dhash=fingerprint(p)
  if sha!=r['sha256']:raise ValueError('Old dataset image identity changed')
  old_fingerprints.append({**r,'path':p.relative_to(ROOT/'data').as_posix(),'dhash':dhash,'frozen':True})
 clusters=group_duplicate_photos([*old_fingerprints,*new]);hold=[];allowed=[]
 for cluster in clusters:
  new_rows=[r for r in cluster if not r.get('frozen')]
  if not new_rows:continue
  if any(r.get('frozen')for r in cluster) or len({r['label']for r in cluster})>1:
   hold.extend({'path':r['path'],'reason':'near/exact duplicate links frozen old data or conflicting new label'}for r in new_rows)
  else:allowed.append(new_rows)
 # Source observations remain whole; unknown external capture batches stay external as one group.
 groups={r['path']:r['source_group']for r in new}
 merged=group_capture_batches(allowed,groups)
 internal=[];external=[]
 for cluster in merged:
  if any(r['source']!='inaturalist-cultivated-roots'for r in cluster):external.append(cluster)
  else:internal.append(cluster)
 new_manifest=manifest_rows(split_capture_groups(internal,['carrot','radish'],42))
 old_manifest=[{**r,'path':(OLD/'images'/r['path']).relative_to(ROOT/'data').as_posix()}for r in old]
 combined=old_manifest+new_manifest
 external_manifest=manifest_rows((cluster,'test')for cluster in external)
 table(OUT/'manifest.csv',combined,MANIFEST_FIELDS);table(OUT/'external-manifest.csv',external_manifest,MANIFEST_FIELDS)
 save(OUT/'labels.json',labels)
 table(OUT/'sources.csv',[{**provenance[r['path']],'split':r['split'],'group':r['group']}for r in new_manifest+external_manifest],['work_path','label','split','group','source','id','path','source_sha256','source_label','source_url','download_url','author','license','source_group','country','quality_grade','captive','organ','review'])
 checked=read_manifest(OUT/'manifest.csv')
 assert len(checked)==len(combined)
 assert all(digest(OLD/name)==sha for name,sha in frozen.items())
 for r in old_manifest:assert r in checked
 report={'task':'crop_identification','scope':'development-only 16-class expansion candidate','data_root':'data','old_frozen_identity':frozen,'collection_snapshot_sha256':digest(OUT/'collection.snapshot.json'),'review_decisions_sha256':digest(review)if review.exists()else None,'old_images_referenced_not_copied':len(old_manifest),'old_final_test_images':sum(r['split']=='test'for r in old),'new_internal_images':len(new_manifest),'new_groups':len({r['group']for r in new_manifest}),'new_counts':{label:dict(Counter(r['split']for r in new_manifest if r['label']==label))for label in ['carrot','radish']},'external_images':len(external_manifest),'external_by_source':dict(Counter(provenance[r['path']]['source']for r in external_manifest)),'held_new_rows':hold,'invalid':invalid,'manual_review_decisions':decisions,'limitation':'source labels plus deterministic sample review; no domestic field validation, no active bundle replacement'}
 save(OUT/'manifest.report.json',report);print(json.dumps(report,ensure_ascii=True),flush=True)
if __name__=='__main__':prepare()
