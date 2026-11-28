"""Collect a bounded, licensed, new-author leaf challenge candidate pool; no model filtering.
Photos are not yet accepted as leaf-only until manual visual QC. Do not modify old data.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,re,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import httpx
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'data/crop-identification/leaf-expansion';OUT=BASE/'sources/inaturalist-new-authors'
LICENSES={'cc0':'https://creativecommons.org/publicdomain/zero/1.0/','cc-by':'https://creativecommons.org/licenses/by/4.0/','cc-by-sa':'https://creativecommons.org/licenses/by-sa/4.0/'}
TARGETS={'radish':{'taxon':995125,'scientific_name':'Raphanus raphanistrum sativus','limit':240},'carrot':{'taxon':123454,'scientific_name':'Daucus carota sativus','limit':160},'tomato':{'scientific_name':'Solanum lycopersicum','limit':240},'cucumber':{'scientific_name':'Cucumis sativus','limit':160}}

def save(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def normalized(value):
 value=re.sub(r'\([^)]*\)','',value or'').replace('©','').strip();value=re.sub(r',.*','',value)
 return re.sub(r'[^\w]','',value).casefold()

def previous_identities():
 authors=set();photos=set();observations=set();paths=[ROOT/'data/crop-identification/prepared/sources.csv',ROOT/'data/crop-identification/expansion/round2/prepared/sources.csv',ROOT/'data/crop-identification/expansion/round2/prepared/frozen-final779-sources.csv',ROOT/'data/crop-identification/expansion/round2/challenge/sources.csv',ROOT/'data/crop-identification/expansion/round2/root-challenge-v2/sources.csv']
 for path in paths:
  for row in csv.DictReader(path.open(encoding='utf-8-sig')):
   name=normalized(row.get('author',''))
   if name:authors.add(name)
   for value in row.values():
    if not isinstance(value,str):continue
    photos.update(re.findall(r'(?:photos/|inat-photo:|inat-)(\d+)',value));observations.update(re.findall(r'(?:observations/|observation:)(\d+)',value))
 return authors,photos,observations

def collect():
 if(OUT/'collection.json').exists():raise FileExistsError('Candidate collection exists; do not overwrite a QC/frozen challenge')
 authors,photos,observations=previous_identities();rows=[];excluded=Counter()
 with httpx.Client(timeout=40,follow_redirects=True,headers={'User-Agent':'AgriVision-small-licensed-leaf-audit/1.0'})as client:
  for label,target in TARGETS.items():
   if'taxon'not in target:
    result=client.get('https://api.inaturalist.org/v1/taxa/autocomplete',params={'q':target['scientific_name'],'per_page':10});result.raise_for_status();taxa=result.json();save(OUT/f'{label}-taxonomy.json',taxa);matches=[r for r in taxa['results']if r['name']==target['scientific_name']];assert len(matches)==1;target['taxon']=matches[0]['id'];time.sleep(1.1)
   cache=OUT/f'{label}-observations.json'
   if cache.exists():data=json.loads(cache.read_text(encoding='utf8'))
   else:
    records=[]
    for page in[1,2,3]:
     response=client.get('https://api.inaturalist.org/v1/observations',params={'taxon_id':target['taxon'],'photos':'true','photo_license':'cc0,cc-by,cc-by-sa','quality_grade':'any','captive':'true','per_page':200,'page':page,'order_by':'id','order':'desc'});response.raise_for_status();value=response.json();records.extend({'id':r['id'],'uri':r.get('uri'),'captive':r.get('captive'),'quality_grade':r.get('quality_grade'),'observed_on':r.get('observed_on'),'taxon':{k:(r.get('taxon')or{}).get(k)for k in ['id','name','rank','ancestor_ids']},'user':{k:(r.get('user')or{}).get(k)for k in ['id','login']},'photos':[{k:p.get(k)for k in ['id','url','license_code','attribution']}for p in r.get('photos',[])]}for r in value['results']);time.sleep(1.1)
     if len(records)>=value['total_results']:break
    data={'target':target,'records':records,'query_role':'new-author independent leaf-only challenge candidates, pending human QC'};save(cache,data)
   label_rows=[]
   for record in data['records']:
    if(record.get('taxon')or{}).get('id')!=target['taxon']or not record.get('captive'):excluded['nonexact_or_noncaptive']+=1;continue
    user=record.get('user')or{};names=[normalized(user.get(k,''))for k in ['login','name']];attributions=[normalized(p.get('attribution',''))for p in record.get('photos',[])]
    if str(record['id'])in observations or any(name and name in authors for name in names+attributions):excluded['previous_observation_or_author']+=1;continue
    for photo in record.get('photos',[])[:2]:
     number=str(photo['id']);license=photo.get('license_code')
     if number in photos or license not in LICENSES:excluded['previous_photo_or_license']+=1;continue
     url=photo['url'].replace('/square.','/medium.')
     if not url.startswith('https://'):continue
     label_rows.append({'id':'inat-photo:'+number,'label':label,'taxon_id':target['taxon'],'source':'inaturalist-new-authors-leaf','source_label':record['taxon']['name'],'source_url':record.get('uri')or f'https://www.inaturalist.org/observations/{record["id"]}','download_url':url,'license':LICENSES[license],'license_code':license,'author':photo.get('attribution',''),'observer_login':user.get('login'),'observer_id':user.get('id'),'author_group':'inat-author:'+str(user.get('id')),'observation_id':record['id'],'group':'inat-observation:'+str(record['id']),'download_variant':'official_medium','domain':'pending_leaf_only_visual_QC','path':(OUT/'images'/label/(number+'.jpg')).relative_to(ROOT).as_posix()})
     if len(label_rows)>=target['limit']:break
    if len(label_rows)>=target['limit']:break
   rows.extend(label_rows);print(label,'candidates',len(label_rows),flush=True)
 def download(row):
  path=ROOT/row['path'];path.parent.mkdir(parents=True,exist_ok=True)
  if not path.exists():
   with httpx.Client(timeout=40,follow_redirects=True)as client:response=client.get(row['download_url']);response.raise_for_status();payload=response.content
   if len(payload)>10_000_000:raise ValueError('Unexpectedly large medium image')
   with Image.open(__import__('io').BytesIO(payload))as image:image.load()
   path.write_bytes(payload)
  with Image.open(path)as image:image.load();row.update(width=image.width,height=image.height)
  row['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();return row
 done=[];failures=[]
 with ThreadPoolExecutor(max_workers=3)as pool:
  futures={pool.submit(download,row):row for row in rows}
  for future in as_completed(futures):
   try:done.append(future.result())
   except Exception as exc:failures.append({'id':futures[future]['id'],'error':str(exc)[:120]})
   if(len(done)+len(failures))%40==0:print('Downloaded',len(done),'of',len(rows),'failed',len(failures),flush=True)
 done.sort(key=lambda r:(r['label'],r['observation_id'],r['id']));save(OUT/'collection.json',{'role':'not training; new-author candidate pool; no predictions consulted','targets':TARGETS,'previous_authors_excluded':len(authors),'source_exclusions':dict(excluded),'images':done,'failures':failures})
 review=BASE/'review';review.mkdir(parents=True,exist_ok=True)
 for label in TARGETS:
  chosen=[r for r in done if r['label']==label]
  for start in range(0,len(chosen),80):
   batch=chosen[start:start+80];canvas=Image.new('RGB',(1600,10*166),'white');draw=ImageDraw.Draw(canvas)
   for i,row in enumerate(batch):
    with Image.open(ROOT/row['path'])as image:tile=ImageOps.contain(ImageOps.exif_transpose(image).convert('RGB'),(194,136))
    x=(i%8)*200;y=(i//8)*166;canvas.paste(tile,(x,y));draw.text((x,y+138),f'{start+i}: '+row['id'].split(':')[-1],fill='black')
   canvas.save(review/f'inat-{label}-{start//80:02d}.jpg',quality=92)
 print(json.dumps({'images':len(done),'by_label':dict(Counter(r['label']for r in done)),'failed':len(failures)}),flush=True)
if __name__=='__main__':collect()
