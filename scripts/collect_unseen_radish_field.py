from pathlib import Path
import json,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import httpx
from ml.agrivision_ml.preprocessing.source_collection import download_file
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/crop-identification/expansion/round2/sources/vzt878hwdn'
def collect():
 d=json.loads((BASE/'inventory.json').read_text(encoding='utf-8'));raw=sorted([r for r in d['files']if d['folders'].get(r.get('folder_id','root'),'')=='RAW DATA/Radish Leaves'],key=lambda r:r['filename'])
 n=min(96,len(raw));selected=[raw[round(i*(len(raw)-1)/(n-1))]for i in range(n)]if n>1 else raw
 plan={'scope':'untouched new provider field challenge; not training or parameter selection','source':'https://data.mendeley.com/datasets/vzt878hwdn/1','author':'Md Jahidul Alam Sagar','license':'https://creativecommons.org/licenses/by/4.0/','selection':'96 evenly spread original filenames before prediction; never resized/augmented variants','official_raw_radish_files':len(raw),'planned':len(selected),'bytes':sum(r['size']for r in selected),'records':selected}
 (BASE/'challenge-plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:plan[k]for k in ['official_raw_radish_files','planned','bytes']}),flush=True)
 def fetch(record):
  path=BASE/'raw'/record['filename']
  with httpx.Client(follow_redirects=True,timeout=90)as c:download_file(c,record,path,False)
  with Image.open(path)as im:im.load();width,height=im.size
  return {'id':'agrowinter-'+record['id'],'label':'radish','source':'agrowinterleaf-bd-v1','path':path.relative_to(ROOT).as_posix(),'source_url':plan['source'],'author':plan['author'],'license':plan['license'],'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'width':width,'height':height,'group':'agrowinterleaf-bd-v1:radish:unknown-field-batch','domain':'plant','root_variant':'not_visible','evidence_status':'unseen_source_challenge','review':'pending visible-subject review before scoring'}
 images=[];failures=[]
 with ThreadPoolExecutor(max_workers=3)as pool:
  jobs={pool.submit(fetch,r):r for r in selected}
  for future in as_completed(jobs):
   try:images.append(future.result())
   except Exception as exc:failures.append({'id':jobs[future]['id'],'type':type(exc).__name__})
   if(len(images)+len(failures))%12==0:print(json.dumps({'downloaded':len(images),'failed':len(failures)}),flush=True)
 (BASE/'collection.json').write_text(json.dumps({'images':sorted(images,key=lambda r:r['id']),'failures':failures,'role':'unseen source challenge, entire provider excluded from training'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({'complete':len(images),'failed':len(failures)}),flush=True)
if __name__=='__main__':collect()
