"""Freeze the author's original RGB frames and boxes using whole acquisition dates."""
import collections,csv,hashlib,json
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/carrot/sources/optima'
OUT=ROOT/'data/carrot/optima-detection/prepared'
LABEL='carrot_alternaria_leaf_blight'
DATE_SPLIT={'21_11_04':'train','21_09_24':'val','21_09_02':'test'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 index=json.loads((SOURCE/'zip-index.json').read_text(encoding='utf-8'))
 images=[r for r in index['entries']if'/carrot_alternaria/rgb/images/'in r['name']and r['name'].endswith('.png')]
 labels={Path(r['name']).stem:r for r in index['entries']if'/carrot_alternaria/rgb/labels/'in r['name']and r['name'].endswith('.txt')}
 assert len(images)==639 and len(labels)==639
 receipts={r['name']:r for r in json.loads((SOURCE/'extraction-receipts.json').read_text(encoding='utf-8'))}
 rows=[];known=set()
 for item in sorted(images,key=lambda r:Path(r['name']).name):
  path=SOURCE/'original'/item['name'];labelitem=labels[path.stem];labelpath=SOURCE/'original'/labelitem['name']
  for current,info in [(path,item),(labelpath,labelitem)]:
   if not current.is_file()or sha(current)!=receipts[info['name']]['sha256']:raise RuntimeError('Missing or changed official source member: '+str(current))
  digest=sha(path)
  if digest in known:raise RuntimeError('Exact duplicate original frame; group before freezing')
  known.add(digest)
  with Image.open(path)as im:width,height=im.size;im.verify()
  boxes=[]
  for line in labelpath.read_text().splitlines():
   cls,x,y,w,h=map(float,line.split())
   assert cls==0 and w>0 and h>0
   box=[max(0,(x-w/2)*width),max(0,(y-h/2)*height),min(width,(x+w/2)*width),min(height,(y+h/2)*height)]
   assert box[2]>box[0]and box[3]>box[1]and 0<=x<=1 and 0<=y<=1
   boxes.append(box)
  assert boxes
  day=path.name[:8];rows.append({'id':len(rows)+1,'path':path.relative_to(ROOT/'data').as_posix(),'sha256':digest,'width':width,'height':height,'split':DATE_SPLIT[day],'group_id':'optima-france-'+day,'date':day,'original_author_split':path.parent.name,'label':LABEL,'boxes_xyxy':boxes,'annotation_sha256':sha(labelpath),'source_url':'https://zenodo.org/records/8339572','license':'CC-BY-4.0'})
 OUT.mkdir(parents=True,exist_ok=True)
 manifest=OUT/'manifest.json';manifest.write_text(json.dumps(rows,indent=2),encoding='utf-8')
 for split in ['train','val','test']:
  selected=[r for r in rows if r['split']==split];annotations=[]
  for r in selected:
   for x1,y1,x2,y2 in r['boxes_xyxy']:annotations.append({'id':len(annotations)+1,'image_id':r['id'],'category_id':1,'bbox':[x1,y1,x2-x1,y2-y1],'area':(x2-x1)*(y2-y1),'iscrowd':0})
  coco={'info':{'description':'OPTIMA official RGB Alternaria boxes, held by entire acquisition date'},'images':[{'id':r['id'],'file_name':r['path'],'width':r['width'],'height':r['height']}for r in selected],'annotations':annotations,'categories':[{'id':1,'name':LABEL}]}
  (OUT/('coco-'+split+'.json')).write_text(json.dumps(coco,indent=2),encoding='utf-8')
 report={'task':'disease_detection','foreground_labels':[LABEL],'manifest_sha256':sha(manifest),'source_index_sha256':sha(SOURCE/'zip-index.json'),'source_metadata_sha256':sha(ROOT/'data/carrot/sources/audit/optima-6778646.json'),'counts':{s:{'images':sum(r['split']==s for r in rows),'boxes':sum(len(r['boxes_xyxy'])for r in rows if r['split']==s),'groups':len({r['group_id']for r in rows if r['split']==s})}for s in DATE_SPLIT.values()},'max_boxes_per_image':max(len(r['boxes_xyxy'])for r in rows),'image_sizes':dict(collections.Counter(str((r['width'],r['height']))for r in rows)),'author_random_split_used':False,'full_archive_md5_verified':False,'selected_member_crc32_verified':True,'limitations':['Only three acquisition dates from the same French source; individual plants and plots are not identified.','Consecutive frames are correlated; do not count 639 frames or 2475 boxes as independent plants.','All original frames contain author-annotated Alternaria symptoms; no confirmed healthy class.','No carrot Cercospora or root disease capability is trained.','Industrial-camera colours and field views differ from phone close-up images.']}
 (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
