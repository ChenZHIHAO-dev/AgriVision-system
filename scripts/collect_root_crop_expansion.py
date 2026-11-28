"""Collect licensed root-crop candidates separately from the frozen 14-class dataset.
No training or active-model registration; observations and source batches retain group identity.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
import httpx
from PIL import Image,ImageDraw,ImageOps
from scripts.collect_crop_observations import allowed_license,read_url
from ml.agrivision_ml.preprocessing.source_collection import download_file
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/crop-identification/expansion'
LICENSES={'cc0':'https://creativecommons.org/publicdomain/zero/1.0/','cc-by':'https://creativecommons.org/licenses/by/4.0/','cc-by-sa':'https://creativecommons.org/licenses/by-sa/4.0/'}
TARGETS={'carrot':{'name':'胡萝卜','taxon':123454,'scientific_name':'Daucus carota sativus','limit':150},'radish':{'name':'萝卜','taxon':995125,'scientific_name':'Raphanus raphanistrum sativus','limit':220}}

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def inat_candidates(label,target):
 # Cultivated taxonomy alone also includes escaped flowering plants. Require captive observations.
 cache=BASE/'sources/inaturalist'/f'{label}-captive.json'
 if cache.exists():data=json.loads(cache.read_text(encoding='utf-8'))
 else:
  records=[];total=0
  for page in range(1,4):
   params=urlencode({'taxon_id':target['taxon'],'photos':'true','photo_license':'cc0,cc-by,cc-by-sa','quality_grade':'any','captive':'true','per_page':200,'page':page,'order_by':'id','order':'asc'})
   result=json.loads(read_url('https://api.inaturalist.org/v1/observations?'+params));total=result['total_results']
   for row in result['results']:
    records.append({k:row.get(k) for k in ['id','uri','taxon','quality_grade','captive','photos']})
   if len(records)>=min(total,400):break
   time.sleep(1.1)
  data={'provider':'iNaturalist public API','label':label,'target':target,'total_matching_observations':total,'records':records}
  save(cache,data)
 rows=[]
 for record in data['records']:
  if (record.get('taxon') or {}).get('id')!=target['taxon'] or not record.get('captive'):continue
  observation=record.get('uri') or f'https://www.inaturalist.org/observations/{record["id"]}'
  for photo in (record.get('photos') or [])[:3]:
   if photo.get('license_code') not in LICENSES:continue
   number=str(photo['id']);url=photo['url'].replace('/square.','/large.')
   if not url.startswith('https://'):continue
   rows.append({'id':'inat-'+number,'label':label,'source':'inaturalist-cultivated-roots','source_label':(record.get('taxon')or{}).get('name'),'source_url':observation,'download_url':url,'author':photo.get('attribution',''),'license':LICENSES[photo['license_code']],'group':'inat-observation:'+str(record['id']),'country':'unknown','quality_grade':record.get('quality_grade'),'captive':record.get('captive'),'organ':'pending','review':'source_labels_internal_candidate','path':str((BASE/'sources/inaturalist/images'/label/(number+'.jpg')).relative_to(ROOT))})
   if len(rows)>=target['limit']:return rows
 return rows

def fetch_inat(row):
 path=ROOT/row['path'];path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():path.write_bytes(read_url(row['download_url']))
 with Image.open(path)as im:im.load();row.update(width=im.width,height=im.height)
 row['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();return row

def mendeley_candidates():
 inventory=ROOT/'data/crop-identification/sources/expansion-audit-20261127/rtx9ngb68j-inventory.json'
 data=json.loads(inventory.read_text(encoding='utf-8'));rows=[]
 for label,folder,limit in [('carrot','Carrots',26),('radish','Radish',88)]:
  found=[r for r in data['files'] if data['folders'].get(r.get('folder_id','root'),'').replace('\\','/').endswith('/Actual_dataset/'+folder)]
  for record in sorted(found,key=lambda r:r['filename'])[:limit]:
   rows.append({'id':'mendeley-'+record['id'],'label':label,'source':'mendeley-42class-v2','source_label':folder,'source_url':'https://data.mendeley.com/datasets/rtx9ngb68j/2','download_url':record['content_details']['download_url'],'author':'Rabeya Bashri Sumona; John Pritom Biswas; Md Ashiqur Rahman; Mamun Hasan; Sudipto Chaki','license':'https://creativecommons.org/licenses/by/4.0/','group':'mendeley-42class-v2:'+label+':unknown-capture-batch','country':'BD','organ':'harvested-root-source-label','review':'source_labels_external_candidate','path':str((BASE/'sources/mendeley-42class-v2'/label/record['filename']).relative_to(ROOT)),'record':record})
 return rows

def fetch_mendeley(row):
 path=ROOT/row['path']
 with httpx.Client(follow_redirects=True,timeout=90)as c:download_file(c,row.pop('record'),path,False)
 with Image.open(path)as im:im.load();row.update(width=im.width,height=im.height)
 row['sha256']=hashlib.sha256(path.read_bytes()).hexdigest();return row

def collect(fetch_missing_mendeley=False):
 BASE.mkdir(parents=True,exist_ok=True);rows=[];failures=[]
 needed=[r for label,target in TARGETS.items() for r in inat_candidates(label,target)]+[r for r in mendeley_candidates() if fetch_missing_mendeley or (ROOT/r['path']).exists()]
 previous=BASE/'review/collection.json'
 if previous.exists() and not previous.with_name('initial-unfiltered-collection.json').exists():previous.replace(previous.with_name('initial-unfiltered-collection.json'))
 with ThreadPoolExecutor(max_workers=3)as pool:
  jobs={pool.submit(fetch_mendeley if 'record'in row else fetch_inat,row):row for row in needed}
  for future in as_completed(jobs):
   row=jobs[future]
   try:rows.append(future.result())
   except Exception as exc:failures.append({'id':row['id'],'label':row['label'],'error':type(exc).__name__})
   if (len(rows)+len(failures))%25==0:print(f'Collected {len(rows)}/{len(needed)}; failed={len(failures)}',flush=True)
 rows.sort(key=lambda r:(r['label'],r['source'],r['id']))
 save(BASE/'review/collection.json',{'targets':TARGETS,'images':rows,'failures':failures,'labels_are_source_annotations':True})
 from collections import Counter
 print(json.dumps({'downloaded':len(rows),'by_label':dict(Counter(r['label']for r in rows)),'by_source':dict(Counter(r['source']for r in rows)),'failures':len(failures)},ensure_ascii=True),flush=True)
 # Deterministic, spread-out review sheets: no model score involved.
 for label in TARGETS:
  label_rows=[r for r in rows if r['label']==label];step=max(1,len(label_rows)//48);chosen=label_rows[::step][:48]
  canvas=Image.new('RGB',(8*145,6*164),'white');draw=ImageDraw.Draw(canvas)
  for i,row in enumerate(chosen):
   with Image.open(ROOT/row['path'])as im:tile=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(139,136))
   x=i%8*145;y=i//8*164;canvas.paste(tile,(x,y));draw.text((x,y+137),row['id'][-20:],fill='black')
  path=BASE/'review'/f'{label}-contact-sheet.jpg';canvas.save(path,quality=88)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fetch-missing-mendeley',action='store_true',help='Attempt all 26 carrot and 88 radish originals; failed checksum/download remains excluded.')
 collect(parser.parse_args().fetch_missing_mendeley)
