"""Offline root-v2 freeze from already owned official1024 previews; no network or model inference."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from PIL import Image
from ml.agrivision_ml.train import read_manifest
from ml.agrivision_ml.preprocessing.images import fingerprint
from ml.agrivision_ml.preprocessing.groups import group_duplicate_photos,group_capture_batches
from ml.agrivision_ml.preprocessing.manifest import manifest_rows,MANIFEST_FIELDS
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion/round2';SOURCE=BASE/'sources/commons-root-v2';OUT=BASE/'root-challenge-v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def freeze():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Already frozen; no overwriting')
 OUT.mkdir(parents=True,exist_ok=True);fixed=[];identities={}
 for p in [BASE/'prepared/manifest.csv',BASE/'prepared/frozen-final779.csv',BASE/'challenge/manifest.csv',BASE/'unsupported-stress/manifest.csv']:
  identities[p.relative_to(ROOT).as_posix()]=sha(p)
  for r in read_manifest(p):
   digest,dhash=fingerprint(DATA/r['path']);assert digest==r['sha256'];fixed.append({**r,'dhash':dhash,'fixed':True})
 prior_authors={' '.join(r['author'].split()).casefold()for r in csv.DictReader((BASE/'challenge/sources.csv').open(encoding='utf-8-sig'))if r['source']=='wikimedia-commons-root-smoke'}
 decisions=json.loads((SOURCE/'visual-decisions.json').read_text(encoding='utf-8'));new=[];lookup={};held=[]
 for r in decisions['keep']:
  p=ROOT/r['preview_path'];digest,dhash=fingerprint(p);author=' '.join(r['author'].split()).casefold()
  if author in prior_authors:held.append({'id':r['id'],'reason':'prior smoke author'});continue
  with Image.open(p)as im:width,height=im.size
  row={**r,'path':p.relative_to(DATA).as_posix(),'sha256':digest,'dhash':dhash,'source_sha256':digest,'actual_width':width,'actual_height':height,'download_variant':'official_resized_1024','download_url':r['preview_url'],'original_media_sha1_metadata':r['original_sha1'],'original_media_sha1_verified_for_test_input':False,'test_input_is_original_file':False,'group':'root-v2-author:'+hashlib.sha256(author.encode()).hexdigest()[:20]}
  new.append(row);lookup[row['path']]=row
 safe=[]
 for cluster in group_duplicate_photos(fixed+new):
  added=[r for r in cluster if not r.get('fixed')]
  if any(r.get('fixed')for r in cluster)or len({r['label']for r in cluster})>1:held.extend({'id':r['id'],'path':r['path'],'reason':'exact/near duplicate link to frozen cohort or label conflict','matched':[{'path':x['path'],'label':x['label']}for x in cluster if x.get('fixed')][:3]}for r in added)
  elif added:safe.append(added)
 groups={r['path']:r['group']for r in new};manifest=manifest_rows((c,'test')for c in group_capture_batches(safe,groups));sources=[{**lookup[r['path']],**r,'source_author_group':lookup[r['path']]['group']}for r in manifest];counts=Counter(r['label']for r in sources)
 summary={'photos':len(manifest),'label_counts':dict(counts),'authors_per_label':{label:len({' '.join(r['author'].split()).casefold()for r in sources if r['label']==label})for label in counts},'source_author_groups':len({r['group']for r in manifest}),'held':held}
 (OUT/'dedup-draft.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if min(counts.get('carrot',0),counts.get('radish',0))<20:raise ValueError('Below20 per target after honest exclusions; inspect draft')
 table(OUT/'manifest.csv',manifest,MANIFEST_FIELDS)
 fields=['path','label','group','sha256','split','source','source_label','domain','root_variant','evidence_status','id','source_url','author','license','source_sha256','actual_width','actual_height','download_variant','download_url','original_url','original_bytes','original_media_sha1_metadata','original_media_sha1_verified_for_test_input','test_input_is_original_file','source_author_group','review','review_index']
 table(OUT/'sources.csv',sources,fields);read_manifest(OUT/'manifest.csv');assert all(sha(ROOT/p)==digest for p,digest in identities.items())
 report={**summary,'role':'unseen real-root challenge v2, not training/selection/calibration','predictions_consulted':False,'data_root':'data','manifest_sha256':sha(OUT/'manifest.csv'),'sources_sha256':sha(OUT/'sources.csv'),'frozen_input_identities':identities,'download_variant':'official_resized_1024','original_file_bytes_verified_for_this_cohort':False,'network_status':'Original requests429 Retry-After600; stopped all further Commons requests. Root explicitly authorized existing official previews for consistent224/320 test inputs, no mixing4 obtained original files.','excluded_visual':decisions['hold'],'root_variant_counts':dict(Counter(r['root_variant']for r in sources)),'domain_counts':dict(Counter(r['domain']for r in sources)),'limitations':'Real photograph previews with actual outer skin visible; no only-cut-face, art, cooked or leaf-only labels. Author groups conservative, not unique farms. Source originalSHA1 is metadata provenance, not verification of derivative bytes. Not Henan field validation.'}
 (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:report[k]for k in ['photos','label_counts','authors_per_label','source_author_groups','manifest_sha256','sources_sha256']},ensure_ascii=True),flush=True)
if __name__=='__main__':freeze()
