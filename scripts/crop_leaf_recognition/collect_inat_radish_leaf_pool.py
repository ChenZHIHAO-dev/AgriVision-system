"""Independent, exact garden-radish taxon photos; no predictions and no training use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,time
import httpx
from PIL import Image,ImageDraw,ImageOps
from scripts.crop_leaf_recognition.collect_leaf_challenge import previous_identities,normalized,LICENSES

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/crop-identification/leaf-expansion/sources/inaturalist-radish-research'

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
 BASE.mkdir(parents=True,exist_ok=True);authors,photos,observations=previous_identities();rows={}
 existing=ROOT/'data/crop-identification/leaf-expansion/sources/inaturalist-new-authors/collection.json'
 if existing.exists():
  for row in json.loads(existing.read_text(encoding='utf-8'))['images']:
   photos.add(row['id'].split(':')[-1]);observations.add(str(row['observation_id']))
 with httpx.Client(timeout=45,follow_redirects=True,headers={'User-Agent':'AgriVision-licensed-leaf-audit/1.0'})as client:
  for page in [1,2,3]:
   cache=BASE/f'query-{page}.json'
   if cache.exists():data=json.loads(cache.read_text(encoding='utf-8'))
   else:
    response=client.get('https://api.inaturalist.org/v1/observations',params={'taxon_id':995125,
     'photos':'true','photo_license':'cc0,cc-by,cc-by-sa','quality_grade':'research',
     'per_page':100,'page':page,'order_by':'id','order':'desc'})
    response.raise_for_status();raw=response.json();data={'count':raw['total_results'],'records':[]}
    for raw_row in raw['results']:
     row={key:raw_row.get(key)for key in ['id','uri','taxon','photos','captive','quality_grade','observed_on','user']}
     row['taxon']={key:row['taxon'].get(key)for key in ['id','name','rank']}
     row['user']={key:row['user'].get(key)for key in ['id','login','name']}
     data['records'].append(row)
    save(cache,data);time.sleep(1.2)
   for record in data['records']:
    if record['taxon']['id']!=995125 or str(record['id'])in observations:continue
    names=[normalized(record['user'].get(key,''))for key in ['name','login']]
    names += [normalized(photo.get('attribution',''))for photo in record['photos']]
    if any(name and name in authors for name in names):continue
    for photo in record['photos'][:4]:
     number=str(photo['id']);license=photo.get('license_code')
     if number in photos or license not in LICENSES:continue
     url=photo['url'].replace('/square.','/medium.')
     rows[number]={'id':'inat-photo:'+number,'label':'radish','taxon_id':995125,
      'source':'inaturalist-radish-research','source_label':record['taxon']['name'],
      'source_url':record.get('uri')or f'https://www.inaturalist.org/observations/{record["id"]}',
      'download_url':url,'license':LICENSES[license],'author':photo.get('attribution',''),
      'observer_id':record['user']['id'],'observer_login':record['user']['login'],
      'group':'inat-observation:'+str(record['id']),'author_group':'inat-author:'+str(record['user']['id']),
      'observation_id':record['id'],'captive':record['captive'],'quality_grade':'research',
      'domain':'pending_visual_QC','path':(BASE/'images'/(number+'.jpg')).relative_to(ROOT).as_posix()}
     if len(rows)>=360:break
    if len(rows)>=360:break
   print(json.dumps({'page':page,'candidates':len(rows),'total_matching':data['count']}),flush=True)
   if len(rows)>=360 or page*100>=data['count']:break
 def download(row):
  destination=ROOT/row['path'];destination.parent.mkdir(exist_ok=True)
  if not destination.exists():
   with httpx.Client(timeout=40,follow_redirects=True)as client:
    result=client.get(row['download_url']);result.raise_for_status();content=result.content
   if len(content)>10_000_000:raise ValueError('Oversized medium image')
   destination.write_bytes(content)
  with Image.open(destination)as image:image.load();row.update(width=image.width,height=image.height)
  row['sha256']=hashlib.sha256(destination.read_bytes()).hexdigest();return row
 done=[];failed=[]
 with ThreadPoolExecutor(max_workers=2)as executor:
  jobs={executor.submit(download,row):row for row in rows.values()}
  for job in as_completed(jobs):
   try:done.append(job.result())
   except Exception as exc:
    failed.append({'id':jobs[job]['id'],'reason':type(exc).__name__})
    if isinstance(exc,httpx.HTTPStatusError)and exc.response.status_code in [401,403,429]:
     for other in jobs:other.cancel()
     save(BASE/'interrupted.json',{'images':done,'failed':failed,'http':exc.response.status_code});raise
   if(len(done)+len(failed))%50==0:print('downloaded',len(done),'failed',len(failed),flush=True)
 done.sort(key=lambda row:(row['observation_id'],row['id']))
 save(BASE/'collection.json',{'role':'whole-source species challenge only; exact garden-radish taxon, author-labelled naturalized/cultivated status kept; not root cultivar proof; pending full leaf QC; no predictions','images':done,'failures':failed})
 review=ROOT/'data/crop-identification/leaf-expansion/review'
 for start in range(0,len(done),64):
  canvas=Image.new('RGB',(1280,8*156),'white');draw=ImageDraw.Draw(canvas)
  for i,row in enumerate(done[start:start+64]):
   with Image.open(ROOT/row['path'])as image:tile=ImageOps.contain(ImageOps.exif_transpose(image).convert('RGB'),(154,128))
   x=i%8*160;y=i//8*156;canvas.paste(tile,(x,y));draw.text((x,y+132),str(start+i)+' '+row['id'].split(':')[-1],fill='black')
  canvas.save(review/f'inat-radish-research-{start//64:02d}.jpg',quality=93)
 print(json.dumps({'downloaded':len(done),'failed':len(failed)}),flush=True)

if __name__=='__main__':main()
