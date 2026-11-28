"""Propose leaf-species additions while preserving every original crop/disease split.

Author disease labels establish crop identity only. Original disease test/unsupported images
are never training/validation inputs. Only new prepared leaf ROI files are materialized.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,random
from collections import defaultdict,Counter
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from ml.agrivision_ml.preprocessing.images import fingerprint,write_work_jpeg,decode_rgb
from ml.agrivision_ml.preprocessing.groups import group_duplicate_photos
from ml.agrivision_ml.train import read_manifest
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'data/crop-identification/leaf-expansion';PREP=BASE/'prepared';REVIEW=BASE/'review';OLD=ROOT/'data/crop-identification/expansion/round2/prepared'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_csv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def table(p,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def representative_rows(rows,limit,max_per_group=12):
 # Deterministic group-first round robin; multiple views never count as independent leaves.
 groups=defaultdict(list)
 for r in rows:groups[r['group']].append(r)
 for g in groups:groups[g].sort(key=lambda r:r['sha256'])
 result=[]
 for i in range(max_per_group):
  for g in sorted(groups):
   if i<len(groups[g]):result.append(groups[g][i])
   if len(result)>=limit:return result
 return result

def proposal():
 if(PREP/'manifest.csv').exists():raise FileExistsError('Species leaf dataset already frozen')
 REVIEW.mkdir(parents=True,exist_ok=True);replay=[];new=[];dependencies={}
 for row in load_csv(OLD/'sources.csv'):
  replay.append({**row,'path':'data/'+row['path'],'pool':'replay','original_label':row['label'],'original_manifest':str((OLD/'manifest.csv').relative_to(ROOT))})
 dependencies[str((OLD/'manifest.csv').relative_to(ROOT))]=sha(OLD/'manifest.csv')
 # Existing disease prepared group split is authoritative and remains unchanged.
 for crop in ['wheat','maize','peanut','tomato','cucumber','radish']:
  base=ROOT/'data'/crop/'prepared';m=read_manifest(base/'manifest.csv');source={r['path']:r for r in load_csv(base/'sources.csv')};candidates=[]
  for row in m:
   if row['split']not in {'train','val'}:continue
   s=source[row['path']]
   if crop!='radish'and s.get('part')not in ['leaf','叶片']:continue
   path=row['path']if crop=='radish'else(base/'images'/row['path']).relative_to(ROOT).as_posix()
   candidates.append({**s,**row,'path':path,'label':crop,'group':'leaf:'+crop+':'+row['group'],'pool':'new_leaf','domain':'leaf','original_label':row['label'],'original_group':row['group'],'original_manifest':(base/'manifest.csv').relative_to(ROOT).as_posix(),'role':'species_only; author crop identity; disease label is provenance, not a new diagnosis truth'})
  for split,limit in [('train',400),('val',80)]:new.extend(representative_rows([r for r in candidates if r['split']==split],limit))
  dependencies[(base/'manifest.csv').relative_to(ROOT).as_posix()]=sha(base/'manifest.csv');dependencies[(base/'sources.csv').relative_to(ROOT).as_posix()]=sha(base/'sources.csv')
 # Author lesion boxes provide crop=carrot leaf context, not a healthy label.
 carrot=ROOT/'data/carrot/optima-detection/prepared/manifest.json'
 if carrot.exists():
  candidates=[]
  for row in json.loads(carrot.read_text(encoding='utf8')):
   if row['split']not in {'train','val'}:continue
   box=max(row['boxes_xyxy'],key=lambda b:(b[2]-b[0])*(b[3]-b[1]));x1,y1,x2,y2=box
   if min(x2-x1,y2-y1)<96:continue
   px=(x2-x1)*.15;py=(y2-y1)*.15;box=[max(0,int(x1-px)),max(0,int(y1-py)),min(row['width'],int(x2+px)),min(row['height'],int(y2+py))]
   original=ROOT/'data'/row['path'];assert sha(original)==row['sha256'];name=row['sha256']+'-largest-lesion-context.jpg';path=PREP/'roi/carrot'/name
   if not path.exists():
    with decode_rgb(original.read_bytes())as image:write_work_jpeg(image.crop(box),path)
   digest,_=fingerprint(path)
   candidates.append({'path':path.relative_to(ROOT).as_posix(),'label':'carrot','group':'leaf:'+row['group_id'],'sha256':digest,'split':row['split'],'source':'optima-france-carrot-leaf-context','source_url':row['source_url'],'license':row['license'],'source_sha256':row['sha256'],'original_source_path':'data/'+row['path'],'annotation_box':json.dumps(box),'pool':'new_leaf','domain':'leaf_context_roi','original_label':row['label'],'original_group':row['group_id'],'original_manifest':carrot.relative_to(ROOT).as_posix(),'role':'author-labelled carrot lesion context; no healthy/disease-label creation; pending visible-leaf QC'})
  for split,limit in [('train',120),('val',80)]:new.extend(representative_rows([r for r in candidates if r['split']==split],limit,max_per_group=120))
  dependencies[carrot.relative_to(ROOT).as_posix()]=sha(carrot)
 new.sort(key=lambda r:(r['label'],r['split'],r['path']));table(REVIEW/'leaf-additions-proposal.csv',new);table(REVIEW/'replay-proposal.csv',replay);save(REVIEW/'input-lock.json',dependencies)
 for crop in sorted({r['label']for r in new}):
  chosen=[r for r in new if r['label']==crop]
  for start in range(0,len(chosen),80):
   canvas=Image.new('RGB',(1600,10*150),'white');draw=ImageDraw.Draw(canvas)
   for i,row in enumerate(chosen[start:start+80]):
    with Image.open(ROOT/row['path'])as im:tile=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(194,122))
    x=(i%8)*200;y=(i//8)*150;canvas.paste(tile,(x,y));draw.text((x,y+124),f'{start+i} {row["split"]} {row["original_label"][:12]}',fill='black')
   canvas.save(REVIEW/f'trainleaf-{crop}-{start//80:02d}.jpg',quality=90)
 print(json.dumps({'new_leaf':dict(Counter(r['label']+':'+r['split']for r in new)),'replay':dict(Counter(r['split']for r in replay)),'contact_sheets':len(list(REVIEW.glob('trainleaf-*.jpg')))}),flush=True)

def freeze():
 if(PREP/'manifest.csv').exists():raise FileExistsError('Species leaf dataset already frozen')
 qc=json.loads((REVIEW/'leaf-species-qc.json').read_text(encoding='utf8'));assert qc['completed']and not qc['predictions_consulted'];drops=set(qc['drop_paths']);new=[{**r,'domain':qc.get('domain_overrides',{}).get(r['path'],r['domain'])}for r in load_csv(REVIEW/'leaf-additions-proposal.csv')if r['path']not in drops];replay=load_csv(REVIEW/'replay-proposal.csv');held=[]
 for path,digest in json.loads((REVIEW/'input-lock.json').read_text(encoding='utf8')).items():assert sha(ROOT/path)==digest
 # Keep all old identities (including development-test/final/root regression) untouched.
 frozen=[]
 for name in ['frozen-final779.csv']:
  frozen.extend({**r,'path':'data/'+r['path']}for r in load_csv(OLD/name))
 rootreg=[{**r,'path':'data/'+r['path']}for r in load_csv(ROOT/'data/crop-identification/expansion/round2/root-challenge-v2/manifest.csv')]
 keys={kind:{r[kind]for r in replay+frozen+rootreg}for kind in ['path','sha256','group']}
 allowed=[]
 for r in new:
  if any(r[k]in keys[k]for k in keys):held.append({'path':r['path'],'reason':'exact identity overlaps existing crop cohort'});continue
  assert sha(ROOT/r['path'])==r['sha256'];allowed.append(r)
 new=allowed
 # All new-vs-fixed dHash candidates are held conservatively. Existing files/splits stay frozen.
 fingerprinted=[]
 for fixed,rowset in [(True,replay+frozen+rootreg),(False,new)]:
  for row in rowset:
   digest,dhash=fingerprint(ROOT/row['path']);assert digest==row['sha256'];fingerprinted.append({**row,'dhash':dhash,'_fixed':fixed})
 remove=set();near=[]
 for cluster in group_duplicate_photos(fingerprinted):
  additions=[r for r in cluster if not r['_fixed']]
  if not additions:continue
  linked_fixed=any(r['_fixed']for r in cluster)
  cross_split=len({r['split']for r in additions})>1
  # This source was reviewed in full at physical leaf level; generic black-background
  # dHash false positives between proven different leaves were recorded before disease training.
  reviewed_radish=all(r.get('source')=='mendeley-s973cz2jcd-v1'for r in additions)and not linked_fixed
  if linked_fixed or(cross_split and not reviewed_radish):
   for r in additions:remove.add(r['path']);held.append({'path':r['path'],'reason':'near duplicate link to fixed cohort or other new split; conservatively held'})
   near.append({'new_paths':[r['path']for r in additions],'fixed_paths':[r['path']for r in cluster if r['_fixed']],'cross_new_split':cross_split})
 save(REVIEW/'cross-cohort-near-duplicates.json',{'dhash_distance':6,'held_new_images':len(remove),'clusters':near,'radish_manual_identity_exception':'Only existing pre-prediction whole-source physical-leaf review; no pixel/exact duplicate exemption.'})
 new=[r for r in new if r['path']not in remove];combined=replay+new
 # Prefixes only normalize path/group namespaces; old prepared files are never rewritten.
 PREP.mkdir(parents=True,exist_ok=True);fields=['path','label','group','sha256','split'];table(PREP/'sources.csv',combined);table(PREP/'manifest.csv',[{k:r[k]for k in fields}for r in combined]);table(PREP/'frozen-final779.csv',frozen);table(PREP/'root-regression82.csv',rootreg)
 for name,source_file in [('radish-same-source-held-leaf','manifest.csv'),('radish-prior-disease-mosaic','unsupported-mosaic.csv')]:
  items=[{**r,'label':'radish','group':'leaf:radish:'+r['group']}for r in load_csv(ROOT/'data/radish/prepared'/source_file)if r['split']=='test']
  table(PREP/(name+'.csv'),items)
 (PREP/'labels.json').write_bytes((OLD/'labels.json').read_bytes());read_manifest(PREP/'manifest.csv')
 assert not({r['sha256']for r in combined}&{r['sha256']for r in frozen+rootreg})
 report={'data_root':'.','old_replay':dict(Counter(r['split']for r in replay)),'new_leaf_counts':dict(Counter(r['label']+':'+r['split']for r in new)),'new_leaf_groups':{label:{split:len({r['group']for r in new if r['label']==label and r['split']==split})for split in ['train','val']}for label in sorted({r['label']for r in new})},'held':held,'new_domain_counts':dict(Counter(r['domain']+':'+r['split']for r in new)),'disease_final_or_mosaic_to_train':False,'original_inputs':json.loads((REVIEW/'input-lock.json').read_text(encoding='utf8')),'manifest_sha256':sha(PREP/'manifest.csv'),'sources_sha256':sha(PREP/'sources.csv'),'labels_sha256':sha(PREP/'labels.json'),'qc_sha256':sha(REVIEW/'leaf-species-qc.json'),'limitations':['Old14 replay organ=unknown is not evidence of absent leaf training.','Radish leaf identity cannot determine white/red root cultivar.','New images come from existing author-labelled crop disease sources; labels are crop species only.','Source-specific capture group limitations remain; carrot ROI is leaf context, not guaranteed isolated leaf.','Frozen779/root82 are previously seen regression, never architecture/epoch selection.','Independent challenge controlled separately by root; no source from it may enter train/val.']}
 save(PREP/'manifest.report.json',report);print(json.dumps(report,ensure_ascii=True),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['propose','freeze']);args=parser.parse_args();proposal()if args.action=='propose'else freeze()
