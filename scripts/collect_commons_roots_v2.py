"""Collect original-media metadata and preview photos for a larger unseen root challenge.
Only explicit per-photo open licenses; metadata/subject review precedes original acquisition and predictions.
"""
from __future__ import annotations
import hashlib,json,re,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlparse
import httpx
from PIL import Image
from scripts.collect_crop_observations import allowed_license
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/crop-identification/expansion/round2/sources/commons-root-v2'
CATEGORIES={'carrot':['Category:Carrots with greens','Category:Carrot harvest','Category:Carrots'],'radish':['Category:White radishes','Category:Daikon','Category:Korean radish','Category:White radishes in China']}
EXCLUDE=re.compile(r'cake|juice|soup|salad|stew|poriyal|idli|halwa|pickled|pickle|dried|kiriboshi|drawing|illustration|painting|sculpture|carving|oroshi|tak(u|a)an|turnip|gourmet|cooked|roasted|boiled',re.I)
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def clean(s):return re.sub('<[^>]+>','',s or'').strip()
def collect():
 BASE.mkdir(parents=True,exist_ok=True);candidates={};excluded=[];old=json.loads((BASE.parent/'commons-root-smoke/collection.json').read_text(encoding='utf-8'));oldids={r['id']for r in old['images']}
 with httpx.Client(follow_redirects=True,timeout=45,headers={'User-Agent':'AgriVision-dataset-research/1.0'})as client:
  for label,categories in CATEGORIES.items():
   for category in categories:
    params={'action':'query','format':'json','generator':'categorymembers','gcmtitle':category,'gcmnamespace':6,'gcmlimit':100,'prop':'imageinfo','iiprop':'url|sha1|extmetadata|size','iiurlwidth':1024}
    response=client.get('https://commons.wikimedia.org/w/api.php',params=params);response.raise_for_status();d=response.json();save(BASE/'metadata'/(category.replace(':','_').replace(' ','_')+'.json'),d)
    for page in d.get('query',{}).get('pages',{}).values():
     info=(page.get('imageinfo')or[{}])[0];meta=info.get('extmetadata',{});lic=meta.get('LicenseUrl',{}).get('value','');ident='commons-'+str(page['pageid']);description=clean(meta.get('ImageDescription',{}).get('value',''))
     reason=None
     if ident in oldids:reason='previous Commons acquisition/smoke page excluded'
     elif not allowed_license(lic):reason='no accepted explicit per-photo CC license'
     elif not info.get('url','').startswith('https://upload.wikimedia.org/'):reason='not official Commons media host'
     elif not page['title'].lower().endswith(('.jpg','.jpeg','.png')):reason='not supported original static photo format'
     elif info.get('size',0)>20*1024*1024 or info.get('width',0)*info.get('height',0)>50000000:reason='original exceeds predefined resource bound'
     elif EXCLUDE.search(page['title']+' '+description):reason='predeclared cooked/art/other-taxon textual exclusion'
     if reason:excluded.append({'id':ident,'title':page['title'],'reason':reason});continue
     row={'id':ident,'pageid':page['pageid'],'label':label,'source':'wikimedia-commons-root-v2','source_label':page['title'],'source_url':info['descriptionurl'],'original_url':info['url'],'preview_url':info.get('thumburl')or info['url'],'original_sha1':info['sha1'],'original_bytes':info['size'],'author':clean(meta.get('Artist',{}).get('value','')),'license':lic,'description':description,'categories':meta.get('Categories',{}).get('value',''),'queried_category':category,'group':'commons-author:'+hashlib.sha256(clean(meta.get('Artist',{}).get('value','')).encode()).hexdigest()[:16],'domain':'root','root_variant':'carrot_root_visible'if label=='carrot'else'white_or_pale_root_visible','evidence_status':'unseen_root_challenge_v2','review':'pending complete visual review before original photo selection and prediction'}
     if ident in candidates and candidates[ident]['label']!=label:excluded.append({'id':ident,'reason':'conflicting source category labels'});candidates.pop(ident,None);continue
     candidates[ident]=row
    print(json.dumps({'category':category,'candidate_records':len(candidates)}),flush=True);time.sleep(.7)
  # Deterministic bounded candidate pool, never based on scores; reserve multiple categories/authors.
  pool=[]
  for label in CATEGORIES:
   rows=sorted([r for r in candidates.values()if r['label']==label],key=lambda r:(r['queried_category'],r['source_label']))
   pool.extend(rows[:100])
  save(BASE/'candidate-plan.json',{'targets':{'carrot_min_clear_roots':20,'radish_min_clear_white_roots':20},'selection':'up to100 category/title-sorted eligible new pages per label, no model predictions','images':pool,'excluded':excluded})
  def fetch(row):
   target=BASE/'preview'/(str(row['pageid'])+'.jpg')
   if not target.exists():
    with client.stream('GET',row['preview_url'])as response:
     response.raise_for_status();parts=[];n=0
     for chunk in response.iter_bytes(65536):
      n+=len(chunk)
      if n>20*1024*1024:raise ValueError('Preview exceeds bound')
      parts.append(chunk)
    target.parent.mkdir(exist_ok=True);target.write_bytes(b''.join(parts))
   with Image.open(target)as im:im.load()
   return {**row,'preview_path':target.relative_to(ROOT).as_posix()}
  images=[];failures=[]
  with ThreadPoolExecutor(max_workers=3)as threads:
   jobs={threads.submit(fetch,row):row for row in pool}
   for future in as_completed(jobs):
    try:images.append(future.result())
    except Exception as exc:failures.append({'id':jobs[future]['id'],'error':type(exc).__name__})
    if(len(images)+len(failures))%25==0:print(json.dumps({'previews':len(images),'failed':len(failures)}),flush=True)
 save(BASE/'preview-collection.json',{'images':sorted(images,key=lambda r:(r['label'],r['source_label'])),'failures':failures,'excluded':excluded,'predictions_consulted':False})
 from PIL import ImageDraw,ImageOps
 for label in CATEGORIES:
  rows=[r for r in sorted(images,key=lambda r:r['source_label'])if r['label']==label]
  for sheet in range((len(rows)+47)//48):
   canvas=Image.new('RGB',(8*145,6*164),'white');draw=ImageDraw.Draw(canvas)
   for i,row in enumerate(rows[sheet*48:sheet*48+48]):
    with Image.open(ROOT/row['preview_path'])as im:tile=ImageOps.contain(im.convert('RGB'),(139,136))
    x=i%8*145;y=i//8*164;canvas.paste(tile,(x,y));draw.text((x,y+137),str(sheet*48+i)+':'+str(row['pageid']),fill='black')
   canvas.save(BASE/(label+f'-review-{sheet}.jpg'),quality=90)
 print(json.dumps({'previewed':len(images),'failed':len(failures),'metadata_excluded':len(excluded)}),flush=True)
if __name__=='__main__':collect()
