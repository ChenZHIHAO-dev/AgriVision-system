"""Second-round development data: preserve the teacher's fold and all original final identities.
Seen root/leaf external sets become development training; their earlier reports remain untouched.
"""
from __future__ import annotations
import csv,hashlib,json
from collections import Counter
from pathlib import Path
from ml.agrivision_ml.train import read_manifest
from ml.agrivision_ml.preprocessing.images import decode_rgb,write_work_jpeg,fingerprint
from ml.agrivision_ml.preprocessing.groups import group_duplicate_photos,group_capture_batches
from ml.agrivision_ml.preprocessing.manifest import manifest_rows,MANIFEST_FIELDS
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion';OUT=BASE/'round2/prepared';OLD=DATA/'crop-identification/prepared';FIRST=BASE/'prepared';FOLD=ROOT/'artifacts/experiments/crop-identification-cv/folds/fold-1/manifest.csv'
RADISH_ROOT=set('102544235 102544521 102544609 116224890 124562335 144674846 293200434 293200591 343062813 397531771 419611670 448099641 45797946 45797969 563375161 599456926 682048893 749578826 767682438 8468279 96440854'.split())
RADISH_WHITE={'144674846','419611670','599456926','767682438'}
CARROT_ROOT=set('103243170 154274771 1627897 1627898 236432633 236432701 236432719 236442453 271659726 31024975 408667924 44333923 581734232 69085693 7068680 7068682 725567807 87442979'.split())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def table(p,rows,fields):
 with p.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def prepare():
 if(OUT/'manifest.report.json').exists():raise FileExistsError('Round2 is frozen; use a new recipe rather than overwriting')
 OUT.mkdir(parents=True,exist_ok=True)
 identities={str(p.relative_to(ROOT)):digest(p)for p in [OLD/'manifest.csv',OLD/'labels.json',OLD/'sources.csv',FIRST/'manifest.csv',FIRST/'sources.csv',FOLD]}
 old=read_manifest(OLD/'manifest.csv');fold=read_manifest(FOLD);first=read_manifest(FIRST/'manifest.csv')
 oldmap={r['path']:r for r in old};old_sources={r['path']:r for r in csv.DictReader((OLD/'sources.csv').open(encoding='utf-8-sig'))};first_sources={r['work_path']:r for r in csv.DictReader((FIRST/'sources.csv').open(encoding='utf-8-sig'))}
 labels=json.loads((FIRST/'labels.json').read_text(encoding='utf-8'));save(OUT/'labels.json',labels)
 fixed=[];provenance={};final=[]
 for row in fold:
  original=oldmap[row['path']];assert original['sha256']==row['sha256'] and original['split']!='test'
  r={**row,'path':(OLD/'images'/row['path']).relative_to(DATA).as_posix()};fixed.append(r)
  provenance[r['path']]={**old_sources[row['path']],'source':old_sources[row['path']].get('source','old14'),'domain':'unknown','root_variant':'not_applicable','evidence_status':'teacher_fold_development_seen','original_prepared_split':original['split'],'original_group':row['group']}
 for row in old:
  if row['split']=='test':final.append({**row,'path':(OLD/'images'/row['path']).relative_to(DATA).as_posix()})
 assert len(fold)==4387 and len(final)==779 and not({r['sha256']for r in fold}&{r['sha256']for r in final})
 for row in first:
  if row['label']not in ['carrot','radish']:continue
  fixed.append(row);source=first_sources[row['path']];photo=source['id'].removeprefix('inat-');root=photo in(RADISH_ROOT if row['label']=='radish'else CARROT_ROOT)
  domain='root'if root else 'plant';variant='unknown_skin'if root else'not_visible'
  if row['label']=='radish'and root:variant='white_or_pale_root_visible'if photo in RADISH_WHITE else'nonwhite_or_uncertain_root_visible'
  provenance[row['path']]={**source,'domain':domain,'root_variant':variant,'evidence_status':'development_seen'if row['split']!='test'else'seen_development_test','original_prepared_split':row['split'],'original_group':row['group']}
 collection=json.loads((BASE/'review/collection.json').read_text(encoding='utf-8'))
 roots=[r for r in collection['images']if r['source']=='mendeley-42class-v2'];radish=[r for r in roots if r['label']=='radish'];red_ids={radish[i]['id']for i in [6,8,25,27,42,54,64,68,83]}
 source_rows=[{**r,'domain':'root','root_variant':('red_skin_root_visible'if r['id']in red_ids else'white_or_pale_root_visible')if r['label']=='radish'else'carrot_root_visible'}for r in roots]
 source_rows.extend({**r,'path':r['path'],'group':r['source_group'],'domain':'leaf','root_variant':'not_visible'}for r in first_sources.values()if r['source']=='mendeley-leaves606-v1')
 bangla=json.loads((BASE/'sources/banglaveg-v4/inventory.json').read_text(encoding='utf-8'))
 source_rows.extend({**r,'label':'radish','domain':'root','root_variant':'white_or_pale_root_visible'}for r in bangla['images']if r['source_label']=='Radish')
 prior={r['source_sha256']:r['work_path']for r in first_sources.values()};new=[];invalid=[]
 for source in source_rows:
  original=ROOT/source['path'];rawsha=digest(original)
  try:
   if rawsha in prior:path=DATA/prior[rawsha]
   else:
    path=OUT/'images'/source['label']/(rawsha+'.jpg')
    if not path.exists():
     with decode_rgb(original.read_bytes(),review_formats=True)as im:write_work_jpeg(im,path)
   sha,dhash=fingerprint(path)
  except Exception as exc:invalid.append({'id':source['id'],'error':str(exc)});continue
  rel=path.relative_to(DATA).as_posix();new.append({'path':rel,'label':source['label'],'sha256':sha,'dhash':dhash,'source_group':source.get('group')or source.get('source_group'),'id':source['id']})
  provenance[rel]={**source,'source_sha256':rawsha,'source_path':source['path'],'evidence_status':'development_seen','original_prepared_split':'external_seen_first_round','original_group':source.get('group')or source.get('source_group')}
 fingerprinted=[]
 for row in fixed+final:
  sha,dhash=fingerprint(DATA/row['path']);assert sha==row['sha256'];fingerprinted.append({**row,'dhash':dhash,'fixed':True})
 allowed=[];held=[]
 for cluster in group_duplicate_photos(fingerprinted+new):
  additions=[r for r in cluster if not r.get('fixed')]
  if any(r.get('fixed')for r in cluster)or len({r['label']for r in cluster})>1:held.extend({'path':r['path'],'reason':'near/exact link to fixed cohort or conflicting label'}for r in additions)
  elif additions:allowed.append(additions)
 groups={r['path']:r['source_group']for r in new};merged=group_capture_batches(allowed,groups);added=manifest_rows((c,'train')for c in merged)
 combined=fixed+added;table(OUT/'manifest.csv',combined,MANIFEST_FIELDS);table(OUT/'frozen-final779.csv',final,MANIFEST_FIELDS)
 source_output=[]
 for row in combined:
  source_output.append({**provenance[row['path']],**row,'original_source_path':provenance[row['path']].get('source_path')or provenance[row['path']].get('path')})
 fields=['path','label','group','sha256','split','source','domain','root_variant','evidence_status','id','source_url','license','author','source_sha256','original_source_path','original_prepared_split','original_group']
 table(OUT/'sources.csv',source_output,fields)
 table(OUT/'frozen-final779-sources.csv',[{**old_sources[Path(r['path']).relative_to('crop-identification/prepared/images').as_posix()],**r,'evidence_status':'frozen_final_repeated_regression','domain':'unknown','root_variant':'not_applicable'}for r in final],fields)
 assert all(digest(ROOT/p)==sha for p,sha in identities.items())
 assert {r['sha256']for r in combined}.isdisjoint({r['sha256']for r in final})
 read_manifest(OUT/'manifest.csv');read_manifest(OUT/'frozen-final779.csv')
 report={'recipe':'round2_seen-source-development_teacher-fold1','data_root':'data','frozen_input_identities':identities,'manifest_sha256':digest(OUT/'manifest.csv'),'sources_sha256':digest(OUT/'sources.csv'),'old14_fold_counts':dict(Counter(r['split']for r in fold)),'new_counts':{label:dict(Counter(r['split']for r in combined if r['label']==label))for label in ['carrot','radish']},'new_domain_split_counts':dict(Counter('|'.join([r['label'],r['split'],r['domain'],r['root_variant']])for r in source_output if r['label']in ['carrot','radish'])),'source_split_counts':dict(Counter(r['source']+'|'+r['split']for r in source_output if r['label']in ['carrot','radish'])),'new_groups':len({r['group']for r in combined if r['label']in ['carrot','radish']}),'frozen_final_images':len(final),'added_seen_source_images':len(added),'held':held,'invalid':invalid,'fresh_external':'PixelCropRobot source reserved in full, not training or selection; separate challenge manifest pending acquisition','limitation':'all old external sets seen and reclassified as development; no claim of independent final accuracy on42/606/Bangla; root variant not a model label; leaves do not establish root skin colour'}
 save(OUT/'manifest.report.json',report);print(json.dumps(report,ensure_ascii=True),flush=True)
if __name__=='__main__':prepare()
