"""Verify and selectively unpack licensed BanglaVeg originals without copying the full image set.

The archive is one source identity. Selected raw members keep their original path; no resized duplicate
or augmented images are counted as originals. This stages source data, not model label registration.
"""
from __future__ import annotations
import argparse,hashlib,json,zipfile,zlib
from collections import Counter
from pathlib import Path
from PIL import Image
from ml.agrivision_ml.preprocessing.source_collection import sha256
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/crop-identification/expansion'
SOURCE=BASE/'sources/banglaveg-v4'
EXPECTED_SHA='2bca0d3e00dc4b4b2cdcc8702d3d44ba7a607c84d8b56a0572d2064ae4578bda'
DEFAULT_CLASSES=['radish','potato','onion','garlic','bean','brinjal']

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def prepare(classes=DEFAULT_CLASSES):
 archive=SOURCE/'Vegetable_Image.zip'
 if sha256(archive)!=EXPECTED_SHA:raise ValueError('BanglaVeg archive checksum differs from official source inventory')
 boundary=(SOURCE/'raw').resolve();boundary.mkdir(parents=True,exist_ok=True)
 inventory=[];photos=[];invalid=[]
 with zipfile.ZipFile(archive) as zipped:
  for member in zipped.infolist():
   if member.is_dir():continue
   target=(boundary/member.filename).resolve()
   if not target.is_relative_to(boundary):raise ValueError('Archive member path leaves raw directory')
   parts=Path(member.filename).parts
   source_label=next((part for part in parts[:-1]if part.casefold()in classes),None)
   selected=bool(source_label and Path(member.filename).suffix.lower()in ['.jpg','.jpeg','.png','.bmp','.webp'])
   inventory.append({'path':member.filename,'size':member.file_size,'compressed_size':member.compress_size,'crc32':f'{member.CRC:08x}','selected':selected})
   if not selected:continue
   if not target.exists()or target.stat().st_size!=member.file_size or zlib.crc32(target.read_bytes())!=member.CRC:
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipped.open(member)as source,target.open('wb')as destination:
     for chunk in iter(lambda:source.read(1024*1024),b''):destination.write(chunk)
   try:
    with Image.open(target)as im:im.load();width,height=im.size
   except Exception as exc:invalid.append({'path':member.filename,'error':type(exc).__name__});continue
   digest=sha256(target)
   photos.append({'id':'banglaveg-'+digest[:24],'source':'banglaveg-v4','source_label':source_label,'path':target.relative_to(ROOT).as_posix(),'source_sha256':digest,'width':width,'height':height,'license':'https://creativecommons.org/licenses/by/4.0/','source_url':'https://data.mendeley.com/datasets/b9rvg4f2st/4','author':'Md Jobayer Ahmed; Ratu Saha; Arpon Kishore Dutta; Mayen Uddin Mojumdar','group':'banglaveg-v4:'+source_label.casefold()+':unknown-capture-batch','review':'source label; pending complete visual/group review; no active model coverage implied'})
 counts=Counter(r['source_label']for r in photos)
 report={'dataset':'BanglaVeg version 4','archive':archive.relative_to(ROOT).as_posix(),'archive_sha256':EXPECTED_SHA,'archive_bytes':archive.stat().st_size,'member_inventory':inventory,'selected_classes':classes,'decoded':len(photos),'counts':dict(counts),'unique_sha256':len({r['source_sha256']for r in photos}),'invalid':invalid,'images':photos,'status':'licensed staged originals; not training automatically; cultivar and capture groups unverified'}
 save(SOURCE/'inventory.json',report)
 print(json.dumps({key:report[key]for key in ['decoded','counts','unique_sha256','invalid','status']}),flush=True)
 return report

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--classes',nargs='+',default=DEFAULT_CLASSES);args=p.parse_args();prepare([v.casefold()for v in args.classes])
