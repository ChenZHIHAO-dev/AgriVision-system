"""Create pre-prediction challenge candidates with author-labelled non-cotyledon target crops.
Training manifests are read only. The candidate sheet is manually reviewed before any challenge scores.
"""
from __future__ import annotations
import csv,hashlib,json,math
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image,ImageOps,ImageDraw
from ml.agrivision_ml.preprocessing.images import decode_rgb,write_work_jpeg
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';BASE=DATA/'crop-identification/expansion/round2';OUT=BASE/'challenge'
COMMONS_KEEP={'4305437':'red_skin_root_visible','5568794':'white_or_pale_root_visible','17296672':'red_skin_root_visible','26134356':'white_or_pale_root_visible','35474450':'carrot_root_visible','39736211':'cut_root_flesh_visible_skin_uncertain','64014492':'carrot_root_visible','70626729':'white_or_pale_root_visible','73331372':'white_or_pale_root_visible','163835906':'carrot_root_visible'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def make():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Do not change a frozen scored challenge')
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True);images=[];held=[]
 policy={'prediction_consulted':False,'pixelcrop':'largest author-annotated non-coty target per photo; short side>=96px and target>=2%frame;8%bbox context, then complete visual QC; raw images kept','commons':'only reviewed clear uncooked roots; title/crop taxonomy ambiguity held;10 known pages fixed before predictions','field':'completed original files must match official SHA, clear in-situ plant then full visual QC; no root colour inferred from leaf'};save(OUT/'review-policy.json',policy)
 def work(source,box=None,stage=''):
  original=ROOT/source['path'];identity=sha(original)+(str(box)if box else'');identifier=hashlib.sha256(identity.encode()).hexdigest()[:24];target=OUT/'images'/source['label']/(identifier+'.jpg')
  if not target.exists():
   with decode_rgb(original.read_bytes(),review_formats=True)as im:
    if box:im=im.crop(box)
    write_work_jpeg(im,target)
  images.append({**source,'id':source['id'],'path':target.relative_to(DATA).as_posix(),'original_source_path':source['path'],'source_sha256':sha(original),'sha256':sha(target),'annotation_box':json.dumps(box)if box else'','annotation_stage':stage,'review':'pending_complete_visual_qc','split':'test'})
 pixel=BASE/'sources/pixelcroprobot';collection=json.loads((pixel/'collection.json').read_text(encoding='utf-8'))
 for source in collection['images']:
  filename=Path(source['source_member']).stem;xml=next((pixel/'annotations').rglob(filename+'.xml'),None)
  if not xml:held.append({'id':source['id'],'reason':'no author plant-presence annotation'});continue
  annotation=ET.parse(xml).getroot();w=float(annotation.findtext('size/width'));h=float(annotation.findtext('size/height'));objects=[]
  for obj in annotation.findall('object'):
   stage=obj.findtext('name')or''
   if stage not in ['carrot','smallleaves','bigleaves','root']:continue
   b=obj.find('bndbox');box=[float(b.findtext(k))for k in ['xmin','ymin','xmax','ymax']];x1,y1,x2,y2=box;short=min(x2-x1,y2-y1);area=max(0,x2-x1)*max(0,y2-y1)
   if short>=96 and area>=.02*w*h:objects.append((area,box,stage))
  if not objects:held.append({'id':source['id'],'reason':'no sufficiently large author-labelled non-coty target'});continue
  area,box,stage=max(objects);x1,y1,x2,y2=box;dx=(x2-x1)*.08;dy=(y2-y1)*.08;sx=source['width']/w;sy=source['height']/h
  box=(max(0,math.floor((x1-dx)*sx)),max(0,math.floor((y1-dy)*sy)),min(source['width'],math.ceil((x2+dx)*sx)),min(source['height'],math.ceil((y2+dy)*sy)))
  work({**source,'domain':'root'if source['label']=='radish'and stage=='root'else'plant','root_variant':'unknown_root_skin'if source['label']=='radish'and stage=='root'else'not_visible','group':'pixelcroprobot:whole-greenhouse-provider:'+source['label']},box,stage)
 field=BASE/'sources/vzt878hwdn';plan=json.loads((field/'challenge-plan.json').read_text(encoding='utf-8'))
 for record in plan['records']:
  p=field/'raw'/record['filename']
  if not p.exists()or sha(p)!=record['content_details']['sha256_hash']:continue
  work({'id':'agrowinter-'+record['id'],'label':'radish','source':'agrowinterleaf-bd-v1','path':p.relative_to(ROOT).as_posix(),'group':'agrowinterleaf-bd-v1:whole-field-provider','domain':'plant','root_variant':'not_visible','evidence_status':'unseen_source_challenge','author':plan['author'],'license':plan['license'],'source_url':plan['source']})
 commons=BASE/'sources/commons-root-smoke';collection=json.loads((commons/'collection.json').read_text(encoding='utf-8'))
 for source in collection['images']:
  page=source['id'].removeprefix('commons-')
  if page in COMMONS_KEEP:work({**source,'root_variant':COMMONS_KEEP[page],'evidence_status':'unseen_root_smoke'})
  else:held.append({'id':source['id'],'reason':'cooked food/artwork/flowers/seedlings/scene/uncertain root taxonomy by complete Commons review'})
 images.sort(key=lambda r:(r['source'],r['label'],r['id']));save(OUT/'candidates.json',{'images':images,'held_before_prediction':held,'policy':policy})
 for source in sorted({r['source']for r in images}):
  rows=[r for r in images if r['source']==source]
  for sheet in range((len(rows)+47)//48):
   canvas=Image.new('RGB',(8*145,6*164),'white');draw=ImageDraw.Draw(canvas)
   for i,row in enumerate(rows[sheet*48:sheet*48+48]):
    with Image.open(DATA/row['path'])as im:tile=ImageOps.contain(im.convert('RGB'),(139,136))
    x=i%8*145;y=i//8*164;canvas.paste(tile,(x,y));draw.text((x,y+137),str(sheet*48+i)+':'+row['label'][:3]+' '+row.get('annotation_stage','')[:5],fill='black')
   canvas.save(OUT/(source+f'-review-{sheet}.jpg'),quality=88)
 from collections import Counter
 print(json.dumps({'candidates':len(images),'by_source_label':dict(Counter(r['source']+'|'+r['label']for r in images)),'held':len(held)},ensure_ascii=True),flush=True)
if __name__=='__main__':make()
