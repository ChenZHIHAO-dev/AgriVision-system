"""Acquire visually approved original Commons root media with official SHA1 verification."""
from __future__ import annotations
import hashlib,json
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import httpx
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/crop-identification/expansion/round2/sources/commons-root-v2'
KEEP={'carrot':[2,4,5,6,7,10,11,15,16,17,19,20,22,23,24,25,29,30,33,34,35,36,39,41,42,43,45,46,47,49,50,51,52,54,55,56,57,58,59,60,62,64,65,67,68,70,71,72,73,76,77,78,79,81],'radish':[6,8,9,11,12,13,14,16,18,19,22,23,24,28,30,31,32,33,34,35,37,40,41,43,44,46,47,48]}
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def acquire():
 d=json.loads((BASE/'preview-collection.json').read_text(encoding='utf-8'));chosen=[];held=[]
 for label,indexes in KEEP.items():
  rows=[r for r in d['images']if r['label']==label]
  for i,row in enumerate(rows):
   if i in indexes:chosen.append({**row,'review':'keep: clear real uncooked whole root, actual skin visible; complete preview review before any model outputs','review_index':i})
   else:held.append({'id':row['id'],'label':label,'index':i,'reason':'cooked/illustrated/only sliced or partial root/plant-only/unclear mixed scene/taxonomy ambiguity; no prediction used'})
 save(BASE/'visual-decisions.json',{'predictions_consulted':False,'keep':chosen,'hold':held,'root_policy':'carrot real complete root; radish actual white/pale outer skin on complete root, not white cut face or leaves; multiple produce in same-class bunch allowed; prior Commons44 pages excluded'})
 print(json.dumps({'visually_kept':{label:len(indexes)for label,indexes in KEEP.items()},'original_bytes':sum(r['original_bytes']for r in chosen)}),flush=True)
 images=[];failures=[]
 with httpx.Client(follow_redirects=True,timeout=60,headers={'User-Agent':'AgriVision-dataset-research/1.0'})as client:
  def fetch(row):
   suffix=Path(row['source_label']).suffix.lower();target=BASE/'originals'/(str(row['pageid'])+suffix)
   valid=target.exists()and target.stat().st_size==row['original_bytes']and hashlib.sha1(target.read_bytes()).hexdigest()==row['original_sha1']
   if not valid:
    with client.stream('GET',row['original_url'])as response:
     response.raise_for_status();parts=[];n=0
     for chunk in response.iter_bytes(65536):
      n+=len(chunk)
      if n>row['original_bytes']or n>20*1024*1024:raise ValueError('Original body exceeds declared resource bound')
      parts.append(chunk)
    content=b''.join(parts)
    if len(content)!=row['original_bytes']or hashlib.sha1(content).hexdigest()!=row['original_sha1']:raise ValueError('Official original-media SHA1/size mismatch')
    target.parent.mkdir(exist_ok=True);temporary=target.with_suffix(target.suffix+'.part');temporary.write_bytes(content);temporary.replace(target)
   with Image.open(target)as im:im.load();width,height=im.size
   return {**row,'path':target.relative_to(ROOT).as_posix(),'source_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'original_sha1_verified':True,'width':width,'height':height}
  with ThreadPoolExecutor(max_workers=3)as pool:
   jobs={pool.submit(fetch,row):row for row in chosen}
   for future in as_completed(jobs):
    try:images.append(future.result())
    except Exception as exc:failures.append({'id':jobs[future]['id'],'error':type(exc).__name__})
    if(len(images)+len(failures))%10==0:print(json.dumps({'verified_originals':len(images),'failed':len(failures)}),flush=True)
 save(BASE/'collection.json',{'images':sorted(images,key=lambda r:(r['label'],r['source_label'])),'failures':failures,'held':held,'role':'unseen original root-only challenge v2, no fitting/selection/calibration'})
 from collections import Counter
 print(json.dumps({'complete':len(images),'by_label':dict(Counter(r['label']for r in images)),'authors':len({r['author']for r in images}),'failed':len(failures)}),flush=True)
if __name__=='__main__':acquire()
