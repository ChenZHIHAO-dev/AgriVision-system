"""Collect author-labelled radish leaf disease JPEGs; verify mirror bytes against primary SHA.

No species-only photo receives a disease/healthy label. No split, training or deployment occurs here.
"""
from __future__ import annotations
import argparse,hashlib,io,json
from collections import Counter,defaultdict
from pathlib import Path
import httpx
from PIL import Image
from ml.agrivision_ml.preprocessing.source_collection import mendeley_inventory,sha256
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/radish/sources/mendeley-s973cz2jcd-v1'
REPO='Project-AgML/radish_leaf_disease_classification'
REVISION='90bf1211f67d647aedb4a5450054bdaf29b53d67'
PARQUET='data/train-00000-of-00001.parquet'
EXPECTED_SHA='39e2fa42119ddfc33b6c62e256f0f13b52972aef66adad4c0d0e0020e7dc4bbd'
EXPECTED_BYTES=472495756
LABELS={'Radish Black leaf spot':'radish_black_leaf_spot','Radish Downey mildew':'radish_downy_mildew','Radish flea beetle':'radish_flea_beetle','Radish Fresh leaf':'healthy','Radish Mosaic virus':'radish_mosaic'}
def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def inventory():
 target=BASE/'inventory.json'
 if target.exists():return json.loads(target.read_text(encoding='utf8'))
 with httpx.Client(follow_redirects=True,timeout=60)as client:
  meta,files,folders=mendeley_inventory(client,{'dataset_id':'s973cz2jcd','version':1})
 result={'source_url':'https://data.mendeley.com/datasets/s973cz2jcd/1','license':'https://creativecommons.org/licenses/by/4.0/','metadata':meta,'files':files,'folders':{k:v.as_posix()for k,v in folders.items()}}
 save(target,result);return result

def fetch_archive():
 target=BASE/'agml-source.parquet'
 if target.exists()and target.stat().st_size==EXPECTED_BYTES and sha256(target)==EXPECTED_SHA:return target
 partial=target.with_suffix('.parquet.part');url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{PARQUET}'
 with httpx.Client(follow_redirects=True,timeout=120)as client:
  with client.stream('GET',url)as response:
   response.raise_for_status();size=0;digest=hashlib.sha256()
   with partial.open('wb')as out:
    for chunk in response.iter_bytes(1024*1024):
     size+=len(chunk)
     if size>EXPECTED_BYTES:raise ValueError('Mirror exceeds pinned size')
     out.write(chunk);digest.update(chunk)
 if size!=EXPECTED_BYTES or digest.hexdigest()!=EXPECTED_SHA:raise ValueError('Pinned mirror SHA/size mismatch')
 partial.replace(target);return target

def primary_matches(payload,lookup):
 digest=hashlib.sha256(payload).hexdigest()
 if digest not in lookup:raise ValueError('Mirror JPEG has no exact primary author SHA match')
 return digest,lookup[digest]

def collect():
 inv=inventory();assert len(inv['files'])==2801
 lookup=defaultdict(list)
 for r in inv['files']:lookup[r['content_details']['sha256_hash']].append(r)
 archive=fetch_archive();import pyarrow.parquet as pq
 rows=pq.read_table(archive).to_pylist();assert len(rows)==2801
 records=[];seen=set();dimensions=Counter();physical=set()
 for row in rows:
  payload=row['image']['bytes'];digest,matches=primary_matches(payload,lookup)
  with Image.open(io.BytesIO(payload))as image:image.load();width,height=image.size
  destination=BASE/'raw'/f'{digest}.jpg';destination.parent.mkdir(parents=True,exist_ok=True)
  if destination.exists():assert sha256(destination)==digest
  else:destination.write_bytes(payload)
  physical.add(digest);dimensions[f'{width}x{height}']+=1
  for record in matches:
   if record['id']in seen:continue
   seen.add(record['id']);source_label=inv['folders'].get(record.get('folder_id','root'),'')
   if source_label not in LABELS:raise ValueError('Unexpected primary class')
   records.append({'id':record['id'],'path':destination.relative_to(ROOT).as_posix(),'source_filename':record['filename'],'source_label':source_label,'label':LABELS[source_label],'sha256':digest,'width':width,'height':height,'source':'mendeley-s973cz2jcd-v1','source_url':inv['source_url'],'license':'https://creativecommons.org/licenses/by/4.0/','author':'; '.join(' '.join([r.get('first_name',''),r.get('last_name','')]).strip()for r in inv['metadata']['contributors']),'group':'pending_true_leaf_review','review':'pending visual QC and same-leaf grouping; not ready for random image split','mirror_repository':REPO,'mirror_revision':REVISION,'primary_exact_sha_verified':True})
 if len(seen)!=2801:raise ValueError('Not all primary image identities recovered')
 summary={'role':'author-labelled disease/pest/healthy-reference source, not species recognition','source':inv['source_url'],'mirror_revision':REVISION,'mirror_parquet_sha256':EXPECTED_SHA,'mirror_bytes':EXPECTED_BYTES,'records':records,'source_images':len(records),'unique_bytes':len(physical),'dimensions':dict(dimensions),'class_counts':dict(Counter(r['label']for r in records)),'all_image_bytes_verified_against_primary_sha256':True,'known_independent_leaves_from_author':{'healthy':8,'radish_black_leaf_spot':13,'radish_downy_mildew':4,'radish_mosaic':4,'radish_flea_beetle':12},'grouping_warning':'41 author-reported leaves, 6 orientations and15-20 frames/orientation; black velvet laboratory background. Leaf IDs not yet reconstructed. Do not use random image splits or claim2801 independent plants.','healthy_scope':'Author Fresh leaf reference only, not proof of absence of other disease; no species-only183 or root photos relabelled.'}
 save(BASE/'collection.json',summary);print(json.dumps({k:summary[k]for k in ['source_images','unique_bytes','dimensions','class_counts','all_image_bytes_verified_against_primary_sha256']},ensure_ascii=True),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',action='store_true');args=parser.parse_args()
 if args.download:collect()
 else:
  item=inventory();print(json.dumps({'files':len(item['files']),'counts':dict(Counter(item['folders'].get(r.get('folder_id','root'),'')for r in item['files']))}))
