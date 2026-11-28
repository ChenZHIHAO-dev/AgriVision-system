"""Collect licensed Commons leaf candidates. Human QC, never model scores, defines their domain."""
from pathlib import Path
import hashlib,json,re,time
from collections import Counter
import httpx
from PIL import Image,ImageDraw,ImageOps
from scripts.collect_crop_observations import allowed_license
from scripts.crop_leaf_recognition.collect_leaf_challenge import previous_identities,normalized

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/crop-identification/leaf-expansion/sources/commons-leaf-challenge'
QUERIES=[('radish','category','Raphanus sativus (leaves)'),('radish','category','Radish greens'),
 ('radish','search','filetype:bitmap intitle:radish leaf -soup -salad -cooked -sauce'),
 ('radish','search','filetype:bitmap intitle:daikon leaf -soup -salad -cooked -sauce'),
 ('radish','search','filetype:bitmap intitle:"Raphanus sativus" leaf'),
 ('tomato','search','filetype:bitmap intitle:"tomato" leaves'),
 ('tomato','search','filetype:bitmap intitle:"Solanum lycopersicum" leaf')]

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def plain(value):return re.sub('<[^>]+>','',value or'').strip()

def main():
 BASE.mkdir(parents=True,exist_ok=True);authors,_,_=previous_identities();images={};failures=[];excluded=[]
 with httpx.Client(timeout=45,follow_redirects=True,headers={'User-Agent':'AgriVision-licensed-leaf-audit/1.0'})as client:
  for i,(label,kind,query)in enumerate(QUERIES):
   cache=BASE/f'query-{i:02}.json'
   if cache.exists():result=json.loads(cache.read_text(encoding='utf-8'))
   else:
    params={'action':'query','format':'json','prop':'imageinfo','iiprop':'url|sha1|extmetadata|size','iiurlwidth':1024}
    if kind=='category':params.update(generator='categorymembers',gcmtitle='Category:'+query,gcmtype='file',gcmlimit=100)
    else:params.update(generator='search',gsrsearch=query,gsrnamespace=6,gsrlimit=35)
    response=client.get('https://commons.wikimedia.org/w/api.php',params=params);response.raise_for_status();result=response.json();save(cache,result);time.sleep(1)
   for page in result.get('query',{}).get('pages',{}).values():
    identifier='commons-'+str(page['pageid']);info=(page.get('imageinfo')or[{}])[0];meta=info.get('extmetadata',{})
    license=meta.get('LicenseUrl',{}).get('value','');author=plain(meta.get('Artist',{}).get('value',''))
    if not allowed_license(license)or not author or normalized(author)in authors:
     excluded.append({'id':identifier,'reason':'license_missing_or_prior_normalized_author'});continue
    if identifier in images:continue
    target=BASE/'images'/label/(str(page['pageid'])+'.jpg');url=info.get('thumburl')or info.get('url')
    try:
     if not target.exists():
      photo=client.get(url);photo.raise_for_status();payload=photo.content
      if len(payload)>15_000_000:raise ValueError('Oversized source preview')
      target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
     with Image.open(target)as im:im.load();width,height=im.size
     images[identifier]={'id':identifier,'label':label,'source':'wikimedia-commons-leaf-challenge',
      'source_label':page['title'],'source_url':info['descriptionurl'],'download_url':url,
      'author':author,'normalized_author':normalized(author),'license':license,
      'group':'commons-author:'+normalized(author),'author_group':'commons-author:'+normalized(author),
      'path':target.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
      'original_media_sha1':info.get('sha1'),'download_variant':'official_max1024_preview',
      'description':plain(meta.get('ImageDescription',{}).get('value','')),
      'width':width,'height':height,'review':'pending_visual_QC','domain':'pending'}
    except Exception as exc:
     failures.append({'id':identifier,'type':type(exc).__name__})
     if isinstance(exc,httpx.HTTPStatusError)and exc.response.status_code in [401,403,429]:
      save(BASE/'interrupted-collection.json',{'images':list(images.values()),'failures':failures,'excluded':excluded,
       'stopped_http':exc.response.status_code,'retry_after':exc.response.headers.get('Retry-After'),
       'role':'incomplete candidate collection; stopped on source restriction; no retries or route changes'})
      raise
   print(json.dumps({'query':i,'images':len(images),'failed':len(failures)}),flush=True)
 rows=sorted(images.values(),key=lambda row:(row['label'],row['id']))
 save(BASE/'collection.json',{'role':'entire-source challenge only; pending manual leaf QC; no predictions','images':rows,'failures':failures,'excluded':excluded,'author_exclusion':'Normalized public names compared with previous species source tables; aliases are not guaranteed resolved.'})
 review=ROOT/'data/crop-identification/leaf-expansion/review';review.mkdir(exist_ok=True)
 for label in ['radish','tomato']:
  selected=[r for r in rows if r['label']==label]
  for start in range(0,len(selected),48):
   canvas=Image.new('RGB',(1200,8*174),'white');draw=ImageDraw.Draw(canvas)
   for j,row in enumerate(selected[start:start+48]):
    with Image.open(ROOT/row['path'])as image:tile=ImageOps.contain(ImageOps.exif_transpose(image).convert('RGB'),(192,144))
    x=j%6*200;y=j//6*174;canvas.paste(tile,(x,y));draw.text((x,y+147),str(start+j)+' '+row['id'],fill='black')
   canvas.save(review/f'commons-{label}-{start//48:02d}.jpg',quality=92)
 print(json.dumps({'images':len(rows),'counts':dict(Counter(row['label']for row in rows))}),flush=True)

if __name__=='__main__':main()
