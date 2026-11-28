"""Acquire only the public author's reduced carrot/radish photos from non-solid stored RAR members.
The entire provider is reserved as an unseen-source challenge; never used for training or model selection.
"""
from __future__ import annotations
import base64,hashlib,json,zlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import httpx
from PIL import Image
from scripts.pixelcrop_archive import RangeReader
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/crop-identification/expansion/round2/sources/pixelcroprobot'
def save(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def collect():
 index=json.loads((BASE/'zip-members.json').read_text(encoding='utf-8'));record=json.loads((BASE/'record.json').read_text(encoding='utf-8'));file=record['files'][0]
 chosen=sorted([row for row in index['members']if '/864_1152/'in row['path']and row['path'].endswith('.jpg')and any(crop in row['path']for crop in ['Carrot (DAUCS)','Radish (RAPSR)'])],key=lambda row:row['path'])
 assert len(chosen)==1027 and all(r['compression']==0 and not r['solid']and r['bytes']==r['compressed_bytes']for r in chosen)
 save(BASE/'challenge-plan.json',{'role':'unseen_source_challenge_not_selection','source':'https://zenodo.org/records/7433286','license':'https://creativecommons.org/licenses/by/4.0/','planned':len(chosen),'bytes':sum(r['bytes']for r in chosen),'selection':'all author864x1152 carrot/radish photos; no original/resized duplicate counting; no scores consulted','whole_archive_md5_verified':False,'integrity':'HTTPS exact206 ranges, cached+live header equality, uncompressed member CRC32, computed SHA256','members':[r['path']for r in chosen]})
 authors='; '.join(c['name']for c in record['metadata']['creators']);images=[];failures=[]
 with httpx.Client(follow_redirects=True,timeout=90)as client:
  def fetch(row):
   target=(BASE/'raw'/row['path']).resolve();boundary=(BASE/'raw').resolve()
   if not target.is_relative_to(boundary):raise ValueError('Archive path leaves raw source directory')
   if target.exists()and target.stat().st_size==row['bytes']and f'{zlib.crc32(target.read_bytes())&0xffffffff:08x}'==row['crc32']:data=target.read_bytes()
   else:
    reader=RangeReader(file['links']['self'],file['size'],client);reader.seek(row['header_offset']);block=reader.read(row['header_bytes']+row['compressed_bytes'])
    if block[:row['header_bytes']]!=base64.b64decode(row['header_base64']):raise ValueError('Live file header differs from trusted quick-open index')
    data=block[row['header_bytes']:]
    if len(data)!=row['bytes']or f'{zlib.crc32(data)&0xffffffff:08x}'!=row['crc32']:raise ValueError('Source member CRC/size differs')
    target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix('.part');temporary.write_bytes(data);temporary.replace(target)
   with Image.open(target)as im:im.load();width,height=im.size
   label='carrot'if 'Carrot (DAUCS)'in row['path']else'radish';sha=hashlib.sha256(data).hexdigest()
   return {'id':'pixelcrop-'+sha[:24],'label':label,'source':'pixelcroprobot-v1','path':target.relative_to(ROOT).as_posix(),'source_member':row['path'],'source_sha256':sha,'crc32':row['crc32'],'source_url':'https://zenodo.org/records/7433286','license':'https://creativecommons.org/licenses/by/4.0/','author':authors,'width':width,'height':height,'group':'pixelcroprobot:whole-greenhouse-provider:'+label,'domain':'plant','root_variant':'not_visible','evidence_status':'unseen_source_challenge','review':'pending complete visible-subject review before scoring'}
  with ThreadPoolExecutor(max_workers=3)as pool:
   jobs={pool.submit(fetch,row):row for row in chosen}
   for future in as_completed(jobs):
    try:images.append(future.result())
    except Exception as exc:failures.append({'path':jobs[future]['path'],'error':type(exc).__name__})
    if(len(images)+len(failures))%50==0:
     save(BASE/'collection.partial.json',{'images':sorted(images,key=lambda r:r['source_member']),'failures':failures});print(json.dumps({'downloaded':len(images),'failed':len(failures)}),flush=True)
 save(BASE/'collection.json',{'images':sorted(images,key=lambda r:r['source_member']),'failures':failures,'role':'whole provider excluded from model fitting and selection'});print(json.dumps({'complete':len(images),'failed':len(failures)}),flush=True)
if __name__=='__main__':collect()
