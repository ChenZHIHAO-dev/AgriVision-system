from pathlib import Path
import json,zlib,subprocess
import httpx
from scripts.pixelcrop_archive import RangeReader,rar_header
BASE=Path('data/crop-identification/expansion/round2/sources/pixelcroprobot');d=json.loads((BASE/'zip-members.json').read_text(encoding='utf-8'));record=json.loads((BASE/'record.json').read_text(encoding='utf-8'));file=record['files'][0];rows=sorted(d['members'],key=lambda r:r['header_offset']);chunks=[];members=[]
with httpx.Client(follow_redirects=True,timeout=60)as client:
 for previous,nextrow in zip(rows,rows[1:]):
  if not any(k in previous['path']for k in ['Carrot (DAUCS)/864_1152/','Radish (RAPSR)/864_1152/']):continue
  start=previous['header_offset']+previous['header_bytes']+previous['compressed_bytes'];size=nextrow['header_offset']-start
  if size<1024:continue
  reader=RangeReader(file['links']['self'],file['size'],client);reader.seek(start);data=reader.read(size);p=0
  while p<len(data):
   header=rar_header(data[p:]);name=header.get('path','');end=p+header['header_bytes']+header['compressed_bytes']
   if name:
    target=(BASE/'annotations'/name).resolve();boundary=(BASE/'annotations').resolve()
    if not target.is_relative_to(boundary):raise ValueError('Annotation member path leaves target directory')
    members.append({k:header[k]for k in ['path','bytes','compression','crc32']})
   if end<=p or end>len(data):raise ValueError('Annotation block outside bounded range')
   p=end
  chunks.append(data)
def hdr(body):return(zlib.crc32(body)&0xffffffff).to_bytes(4,'little')+body
rar=BASE/'annotations-only.rar';rar.write_bytes(bytes.fromhex('526172211a070100')+hdr(bytes([3,1,0,0]))+b''.join(chunks)+hdr(bytes([3,5,0,0])))
boundary=BASE/'annotations';boundary.mkdir(exist_ok=True);subprocess.run(['tar.exe','-xf',str(rar),'-C',str(boundary)],check=True,capture_output=True)
(BASE/'annotations-inventory.json').write_text(json.dumps({'source':record['links']['self'],'range_bytes':sum(map(len,chunks)),'members':members},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
from collections import Counter
import xml.etree.ElementTree as ET
xml=list(boundary.rglob('*.xml'));labels=Counter(o.findtext('name')for p in xml for o in ET.parse(p).findall('object'))
print(json.dumps({'range_bytes':sum(map(len,chunks)),'annotation_xml':len(xml),'target_labels':dict(labels),'sample_xml':str(xml[0])},ensure_ascii=True),flush=True)
print(xml[0].read_text(encoding='utf-8')[:1800])
