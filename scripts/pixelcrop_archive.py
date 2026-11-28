"""Bounded HTTPS range reader for official public ZIP members; never downloads a full large archive.
Partial acquisition verifies Content-Range and each ZIP member CRC, not the unacquired archive MD5.
"""
from __future__ import annotations
import io,json,re,zipfile,zlib,base64
from pathlib import Path
import httpx
class RangeReader(io.RawIOBase):
 def __init__(self,url,size,client):self.url=url;self.size=size;self.client=client;self.position=0;self.bytes_downloaded=0;self.requests=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.position
 def seek(self,offset,whence=0):
  target=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
  if target<0:raise ValueError('Negative seek')
  self.position=target;return target
 def read(self,n=-1):
  n=self.size-self.position if n<0 else min(n,self.size-self.position)
  if n<=0:return b''
  if n>16*1024*1024:raise ValueError('Refusing unbounded archive read')
  start=self.position;end=start+n-1
  with self.client.stream('GET',self.url,headers={'Range':f'bytes={start}-{end}'})as response:
   if response.status_code!=206 or response.headers.get('content-range')!=f'bytes {start}-{end}/{self.size}':raise ValueError('Exact byte range not honored')
   chunks=[];received=0
   for chunk in response.iter_bytes(65536):
    received+=len(chunk)
    if received>n:raise ValueError('Range body exceeds declared bounded request')
    chunks.append(chunk)
   content=b''.join(chunks)
  if len(content)!=n:raise ValueError('Truncated range response')
  self.position+=n;self.bytes_downloaded+=n;self.requests+=1;return content

def vint(data,pos):
 value=0
 for shift in range(0,70,7):
  byte=data[pos];pos+=1;value|=(byte&127)<<shift
  if not byte&128:return value,pos
 raise ValueError('Invalid RAR variable integer')

def rar_header(data):
 size,p=vint(data,4);end=p+size
 if end>len(data):raise ValueError('Incomplete bounded RAR header')
 if zlib.crc32(data[4:end])&0xffffffff!=int.from_bytes(data[:4],'little'):raise ValueError('RAR header checksum differs')
 kind,p=vint(data,p);flags,p=vint(data,p);extra=packed=0
 if flags&1:extra,p=vint(data,p)
 if flags&2:packed,p=vint(data,p)
 result={'kind':kind,'flags':flags,'header_bytes':end,'compressed_bytes':packed,'extra_bytes':extra,'specific_offset':p}
 if kind in [2,3]:
  fileflags,p=vint(data,p);unpacked,p=vint(data,p);attributes,p=vint(data,p)
  if fileflags&2:p+=4
  crc=None
  if fileflags&4:crc=int.from_bytes(data[p:p+4],'little');p+=4
  comp,p=vint(data,p);host,p=vint(data,p);length,p=vint(data,p)
  result.update(path=data[p:p+length].decode('utf-8'),bytes=unpacked,crc32=f'{crc:08x}'if crc is not None else None,compression=(comp>>7)&7,solid=bool(comp&64),directory=bool(fileflags&1))
 return result

def rar_index(reader):
 reader.seek(8);first=reader.read(4096);main=rar_header(first);p=main['specific_offset'];archiveflags,p=vint(first,p)
 if archiveflags&4:raise ValueError('Solid source cannot be safely sampled independently')
 p=main['header_bytes']-main['extra_bytes'];quick=None
 while p<main['header_bytes']:
  length,q=vint(first,p);end=q+length;kind,q=vint(first,q)
  if kind==1:
   flags,q=vint(first,q)
   if flags&1:offset,q=vint(first,q);quick=8+offset
  p=end
 if not quick:raise ValueError('Source has no quick-open index; refuse full archive scan')
 reader.seek(quick);headerdata=reader.read(4096);header=rar_header(headerdata)
 if header.get('path')!='QO'or header['compression']!=0:raise ValueError('Unsupported quick-open source')
 reader.seek(quick+header['header_bytes']);payload=reader.read(header['compressed_bytes'])
 if header.get('crc32')and f'{zlib.crc32(payload)&0xffffffff:08x}'!=header['crc32']:raise ValueError('Quick-open checksum differs')
 rows=[];p=0
 while p<len(payload):
  expected=int.from_bytes(payload[p:p+4],'little');start=p;p+=4;length,q=vint(payload,p);end=q+length
  if zlib.crc32(payload[p:end])&0xffffffff!=expected:raise ValueError('Cached header checksum differs')
  flags,q=vint(payload,q);offset,q=vint(payload,q);n,q=vint(payload,q);cached=payload[q:q+n];info=rar_header(cached)
  if info['kind']==2 and not info['directory']:
   rows.append({**info,'header_offset':quick-offset,'header_base64':base64.b64encode(cached).decode()})
  p=end
 return rows

def inspect():
 root=Path(__file__).resolve().parents[1];base=root/'data/crop-identification/expansion/round2/sources/pixelcroprobot'
 record=json.loads((base/'record.json').read_text(encoding='utf-8'));file=record['files'][0]
 with httpx.Client(follow_redirects=True,timeout=60)as c:
  reader=RangeReader(file['links']['self'],file['size'],c)
  magic=reader.read(8);reader.seek(0)
  if magic==bytes.fromhex('526172211a070100'):rows=rar_index(reader);format='RAR5 despite .zip filename'
  else:
   with zipfile.ZipFile(reader)as zipped:rows=[{'path':m.filename,'bytes':m.file_size,'compressed_bytes':m.compress_size,'crc32':f'{m.CRC:08x}','header_offset':m.header_offset,'compression':m.compress_type}for m in zipped.infolist()if not m.is_dir()]
   format='ZIP'
  (base/'zip-members.json').write_text(json.dumps({'record':'https://zenodo.org/records/7433286','archive_md5_declared':file['checksum'],'whole_archive_downloaded':False,'actual_format':format,'metadata_range_bytes':reader.bytes_downloaded,'members':rows},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  print(json.dumps({'members':len(rows),'metadata_bytes':reader.bytes_downloaded,'format':format,'examples':[{k:v for k,v in row.items()if k!='header_base64'}for row in rows[:10]]},ensure_ascii=True),flush=True)
if __name__=='__main__':inspect()
