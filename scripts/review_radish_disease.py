"""Review radish source in capture-time order before any model prediction or split."""
from __future__ import annotations
import csv,json,math,re
from collections import defaultdict
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/radish';SOURCE=BASE/'sources/mendeley-s973cz2jcd-v1'
def contact_sheets():
 collection=json.loads((SOURCE/'collection.json').read_text(encoding='utf8'));groups=defaultdict(list)
 for row in collection['records']:groups[row['label']].append(row)
 out=BASE/'review';out.mkdir(parents=True,exist_ok=True);index=[]
 for label,rows in groups.items():
  rows.sort(key=lambda r:r['source_filename'])
  # All frames retained in per-image manifest, representative every8 frames for overview;
  # full-frame sheets are also rendered, not a declaration of completed visual QC.
  for stride,mode in [(8,'overview'),(1,'all')]:
   selected=rows[::stride]
   for page in range(math.ceil(len(selected)/100)):
    batch=selected[page*100:(page+1)*100];canvas=Image.new('RGB',(1800,10*150),(238,238,238));draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(batch):
     with Image.open(ROOT/row['path'])as im:tile=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(174,124))
     x=(i%10)*180;y=(i//10)*150;canvas.paste(tile,(x,y));idx=rows.index(row);draw.text((x,y+125),f'{idx:04d} '+row['source_filename'][13:26],fill='black')
    path=out/f'{label}-{mode}-{page:02d}.jpg';canvas.save(path,quality=90);index.append({'path':path.relative_to(ROOT).as_posix(),'label':label,'mode':mode,'page':page,'indices':[rows.index(r)for r in batch]})
  for idx,row in enumerate(rows):row['capture_index']=idx
 with(out/'capture-order.csv').open('w',encoding='utf-8-sig',newline='')as stream:
  fields=['label','capture_index','source_filename','id','path','sha256'];writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(r for rows in groups.values()for r in rows)
 (out/'contact-sheets.json').write_text(json.dumps({'predictions_consulted':False,'qc_completed':False,'sheets':index},indent=2)+'\n',encoding='utf8');print('Rendered',len(index),'sheets in capture order.',flush=True)
if __name__=='__main__':contact_sheets()
