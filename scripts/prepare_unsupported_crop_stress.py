"""Predeclare same-background unsupported-vegetable stress photos; no model labels or thresholds change."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from ml.agrivision_ml.preprocessing.images import decode_rgb,write_work_jpeg
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion/round2';OUT=BASE/'unsupported-stress'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Stress cohort already frozen')
 OUT.mkdir(parents=True,exist_ok=True)
 source=json.loads((BASE.parent/'sources/banglaveg-v4/inventory.json').read_text(encoding='utf-8'));mapping={'Potato':'potato','Onion':'onion','Garlic':'garlic','Brinjal':'eggplant'};chosen=[]
 for raw,label in mapping.items():
  available=sorted([r for r in source['images']if r['source_label']==raw],key=lambda r:r['path']);selected=[available[round(i*(len(available)-1)/99)]for i in range(100)]
  chosen.extend({**r,'label':label,'domain':'harvested_organ','root_variant':'not_applicable','evidence_status':'unsupported_same_background_stress','group':'banglaveg-v4:'+label+':unknown-capture-batch','expected_supported':False}for r in selected)
 (OUT/'plan.json').write_text(json.dumps({'role':'predeclared unsupported-class stress, not selection/calibration','selection':'100 evenly spread original filenames for each of4 source classes before predictions','provider':'BanglaVeg-v4','groups':'one whole unknown capture batch per class; repeated physical produce is not independent plants','source_label_map':mapping,'bean_excluded':'source label ambiguous','images':chosen},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 candidates=[]
 for row in chosen:
  raw=ROOT/row['path'];assert digest(raw)==row['source_sha256'];work=OUT/'images'/row['label']/(row['source_sha256']+'.jpg')
  if not work.exists():
   with decode_rgb(raw.read_bytes(),review_formats=True)as im:write_work_jpeg(im,work)
  candidates.append({**row,'path':work.relative_to(DATA).as_posix(),'original_source_path':row['path'],'sha256':digest(work),'split':'test'})
 (OUT/'candidates.json').write_text(json.dumps({'images':candidates,'predictions_consulted':False},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 for label in mapping.values():
  rows=[r for r in candidates if r['label']==label];canvas=Image.new('RGB',(1100,1200),'white');draw=ImageDraw.Draw(canvas)
  for i,row in enumerate(rows):
   with Image.open(DATA/row['path'])as im:tile=ImageOps.contain(im.convert('RGB'),(106,105))
   x=i%10*110;y=i//10*120;canvas.paste(tile,(x,y));draw.text((x,y+106),str(i),fill='black')
  canvas.save(OUT/(label+'-review.jpg'),quality=90)
 print(json.dumps({'prepared':len(candidates),'per_class':100,'classes':list(mapping.values())}),flush=True)
if __name__=='__main__':make()
