"""Read official ZIP directory and selectively retrieve original carrot source members.
Validates exact HTTP Content-Range and member CRC; partial archives do not claim full MD5 verification.
"""
import argparse,io,json,struct,time,urllib.request,urllib.error,zipfile,zlib,hashlib
from concurrent.futures import ThreadPoolExecutor
import requests,threading
_SESSIONS=threading.local()
from pathlib import Path
ROOT=Path('data/carrot/sources')
SOURCES={'plantseg':'audit/plantseg-17719108.json','optima':'audit/optima-6778646.json'}
def http_range(url,start,end):
 # Canonical public file route is the same official record/file as the metadata API.
 transport=url.replace('/api/records/','/records/')
 if transport.endswith('/content'):transport=transport[:-8]+'?download=1'
 if not hasattr(_SESSIONS,'session'):
  _SESSIONS.session=requests.Session();_SESSIONS.session.headers['User-Agent']='AgriVision-Research/1.0 noncommercial source audit'
 for attempt in range(3):
  try:
   with _SESSIONS.session.get(transport,headers={'Range':f'bytes={start}-{end}'},timeout=(15,30),stream=True)as response:
    if response.status_code!=206:
     print(json.dumps({'http_error':response.status_code,'retry_after':response.headers.get('Retry-After'),'action':'stop, no automatic retry'}),flush=True);raise RuntimeError('Official source returned non-range HTTP status; stopped')
    if not(response.headers.get('Content-Range')or'').startswith(f'bytes {start}-{end}/'):raise RuntimeError('HTTP Content-Range differs')
    chunks=[];downloaded=0;began=time.monotonic()
    for part in response.iter_content(1024*1024):
     chunks.append(part);downloaded+=len(part)
     if downloaded>end-start+1:raise RuntimeError('Oversized range response')
     if time.monotonic()-began>120:raise requests.exceptions.Timeout('Range transfer exceeded120seconds')
    content=b''.join(chunks)
   if len(content)!=end-start+1:raise RuntimeError('Range length differs')
   return content
  except(requests.exceptions.ConnectionError,requests.exceptions.Timeout)as error:
   _SESSIONS.session.close();_SESSIONS.session=requests.Session();_SESSIONS.session.headers['User-Agent']='AgriVision-Research/1.0 noncommercial source audit'
   if attempt==2:raise
   print(json.dumps({'network_retry':attempt+1,'error':str(error),'backoff_seconds':[2,8][attempt]}),flush=True);time.sleep([2,8][attempt])

def index(source):
 metadata_path=ROOT/SOURCES[source]
 if not metadata_path.exists():
  metadata_path.parent.mkdir(parents=True,exist_ok=True);metadata_path.write_bytes((Path(__file__).parent/'carrot_disease/source-metadata'/metadata_path.name).read_bytes())
 metadata=json.loads(metadata_path.read_text(encoding='utf-8'));entry=next(f for f in metadata['files']if f['key'].endswith('.zip'));url=entry['links']['self'];size=entry['size'];out=ROOT/source;out.mkdir(parents=True,exist_ok=True)
 tail_start=max(0,size-131072);tail=http_range(url,tail_start,size-1);(out/'zip-tail.bin').write_bytes(tail)
 position=tail.rfind(b'PK\x05\x06');eocd=struct.unpack_from('<4s4H2LH',tail,position);count,cd_size,cd_offset=eocd[4],eocd[5],eocd[6]
 if count==65535 or cd_size==0xffffffff or cd_offset==0xffffffff:
  locator=tail.rfind(b'PK\x06\x07',0,position);loc=struct.unpack_from('<4sLQL',tail,locator);offset=loc[2]
  record=tail[offset-tail_start:offset-tail_start+56]if offset>=tail_start else http_range(url,offset,offset+55)
  fields=struct.unpack('<4sQ2H2L4Q',record);count,cd_size,cd_offset=fields[7],fields[8],fields[9]
 cd=http_range(url,cd_offset,cd_offset+cd_size-1);(out/'zip-central-directory.bin').write_bytes(cd)
 if count>65534:raise RuntimeError('This source requires a synthesized ZIP64 directory')
 fake=cd+struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,count,count,cd_size,0,0)
 infos=zipfile.ZipFile(io.BytesIO(fake)).infolist();rows=[]
 for info in infos:rows.append({'name':info.filename,'bytes':info.file_size,'compressed_bytes':info.compress_size,'compression':info.compress_type,'header_offset':info.header_offset,'crc32':info.CRC,'extra_length':len(info.extra)})
 result={'resolved_record_id':metadata['id'],'license':metadata['metadata'].get('license'),'archive_url':url,'archive_bytes':size,'archive_declared_checksum':entry['checksum'],'full_archive_checksum_verified':False,'method':'official HTTP range central directory; original selected entries validated by CRC32','entries':rows}
 (out/'zip-index.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result

def decode_member(info,blob):
 header=struct.unpack_from('<4s5H3L2H',blob)
 if header[0]!=b'PK\x03\x04':raise RuntimeError('Invalid original ZIP member header')
 offset=30+header[-2]+header[-1];compressed=blob[offset:offset+info['compressed_bytes']]
 if len(compressed)!=info['compressed_bytes']:raise RuntimeError('Unusually long local extra field needs a new explicit range')
 if info['compression']==0:result=compressed
 elif info['compression']==8:result=zlib.decompress(compressed,-15)
 else:raise RuntimeError('Unsupported ZIP compression')
 if len(result)!=info['bytes']or zlib.crc32(result)!=info['crc32']:raise RuntimeError('Original member CRC/length mismatch')
 return result

def fetch_selected(record,selected,out):
 receipts_path=out/'extraction-receipts.json'
 previous=json.loads(receipts_path.read_text(encoding='utf-8'))if receipts_path.exists()else[]
 receipts={r['name']:r for r in previous};pending=[]
 for info in selected:
  relative=Path(info['name'])
  if relative.is_absolute()or'..'in relative.parts:raise RuntimeError('Unsafe archive path')
  destination=out/'original'/relative
  if destination.exists():
   content=destination.read_bytes()
   if len(content)!=info['bytes']or zlib.crc32(content)!=info['crc32']:raise RuntimeError('Previously extracted member changed')
   receipts[info['name']]={'name':info['name'],'path':str(destination),'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),'crc32_verified':True}
  else:pending.append(info)
 batches=[]
 for info in sorted(pending,key=lambda row:row['header_offset']):
  start=info['header_offset'];end=min(record['archive_bytes']-1,start+30+len(info['name'].encode('utf-8'))+info['extra_length']+info['compressed_bytes']+1024-1)
  if batches and start<=batches[-1][1]+65536 and end-batches[-1][0]<8*1024*1024:
   batches[-1][1]=max(batches[-1][1],end);batches[-1][2].append(info)
  else:batches.append([start,end,[info]])
 def download(batch):
  start,end,_=batch;print(json.dumps({'range_start':start,'range_bytes':end-start+1}),flush=True);return http_range(record['archive_url'],start,end)
 with ThreadPoolExecutor(max_workers=2)as pool:
  futures={i:pool.submit(download,batches[i])for i in range(min(2,len(batches)))}
  try:
   for batch_index,(start,end,infos)in enumerate(batches):
    blob=futures.pop(batch_index).result()
    for info in infos:
     content=decode_member(info,blob[info['header_offset']-start:]);destination=out/'original'/info['name'];destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(content)
     receipts[info['name']]={'name':info['name'],'path':str(destination),'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest(),'crc32_verified':True}
    receipts_path.write_text(json.dumps(list(receipts.values()),indent=2),encoding='utf-8')
    print(json.dumps({'batch':batch_index+1,'batches':len(batches),'downloaded_bytes':end-start+1,'members':len(infos),'total_saved':len(receipts)}),flush=True)
    time.sleep(.5)
    if batch_index+2<len(batches):futures[batch_index+2]=pool.submit(download,batches[batch_index+2])
  except BaseException:
   for future in futures.values():future.cancel()
   raise
 return list(receipts.values())


def main():
 parser=argparse.ArgumentParser();parser.add_argument('source',choices=SOURCES);parser.add_argument('--select',nargs='*');args=parser.parse_args();out=ROOT/args.source
 record=json.loads((out/'zip-index.json').read_text(encoding='utf-8'))if(out/'zip-index.json').exists()else index(args.source)
 selected=[r for r in record['entries']if args.select and any(pattern.lower()in r['name'].lower()for pattern in args.select)and not r['name'].endswith('/')]
 if args.select:
  fetch_selected(record,selected,out)
 print(json.dumps({'source':args.source,'entries':len(record['entries']),'selected':len(selected),'sample':(selected if args.select else[r for r in record['entries']if'carrot'in r['name'].lower()or'metadata'in r['name'].lower()or'readme'in r['name'].lower()])[:12],'license':record['license']},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
