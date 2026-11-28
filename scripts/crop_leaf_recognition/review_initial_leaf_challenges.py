"""Apply pre-prediction human organ review to the first two complete public-photo pools."""
from pathlib import Path
import hashlib,json
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/crop-identification/leaf-expansion'
TOMATO_SINGLE={7,18,33,43,57,58,81,137,149,176,197}
TOMATO_FOLIAGE={34,38,42,45,52,62,63,68,69,72,75,76,77,78,86,92,101,102,
 118,119,121,129,132,140,157,158,161,168,172,179,182,186,190,198,209,210,213,214,215,216}
COMMONS_LEAF={0:'foliage_only',11:'foliage_only',26:'leaf_single'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 files=[('inaturalist-new-authors','7bd83c673c159d0825d268b7db997e914f2443c6581a86f353f3145bd64c36a5'),
        ('commons-leaf-challenge','15c02226b67419c41755c6e476d7aa87be43f112d408b0f157fdeaf754b0722c')]
 reviewed=[];selected=[]
 for source,digest in files:
  path=BASE/'sources'/source/'collection.json'
  if sha(path)!=digest:raise ValueError('Human-reviewed candidate pool changed')
  rows=json.loads(path.read_text(encoding='utf-8'))['images']
  label_indices=Counter()
  for row in rows:
   index=label_indices[row['label']];label_indices[row['label']]+=1
   domain=None
   if source=='inaturalist-new-authors'and row['label']=='tomato':
    if index in TOMATO_SINGLE:domain='leaf_single'
    elif index in TOMATO_FOLIAGE:domain='foliage_only'
   if source=='commons-leaf-challenge':domain=COMMONS_LEAF.get(index)
   reason=('Clear true leaves; no visible root, fruit or flower used as an identification cue.'if domain else
           'Outside strict leaf cohort: reproductive/harvested organs, cotyledons, broad/mixed context, or unclear mature leaf form; source image retained.')
   if source=='inaturalist-new-authors'and row['label']=='carrot':reason='Only seven candidates; foliage competes with other plants, flowers or food. Not counted as verified carrot leaf-only support.'
   if source=='inaturalist-new-authors'and row['label']=='radish':reason='Pool is dominated by flowers; enlarged frame13 contains an exposed white root. No strict leaf-only example accepted.'
   reviewed.append({'id':row['id'],'source':source,'source_index':index,'label':row['label'],
                    'decision':'keep_leaf'if domain else'outside_leaf_cohort','domain':domain,'reason':reason})
   if domain:
    photo=ROOT/row['path']
    if sha(photo)!=row['sha256']:raise ValueError('Reviewed image bytes changed')
    selected.append({**row,'domain':domain,'review':'human_pre_prediction_leaf_QC',
                     'review_reason':reason,'role':'whole-source held-out species challenge; never train/val'})
 output={'reviewer':'root visual review of every contact sheet, with enlarged doubtful frames',
         'model_predictions_consulted':False,'source_hashes':dict(files),'records':reviewed,
         'selected':selected,'counts':dict(Counter(row['label']+':'+row['domain']for row in selected)),
         'limitations':['Author/source crop labels retained, not independent botanical verification.',
          'Multiple photos may share observation/author; report groups separately.',
          'Commons retrieval stopped after HTTP429; only already downloaded images were reviewed. No route change or immediate retry.']}
 destination=BASE/'review/initial-leaf-human-review.json'
 if destination.exists()and json.loads(destination.read_text(encoding='utf-8'))!=output:
  raise ValueError('Do not overwrite a different human review')
 destination.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'reviewed':len(reviewed),'selected':len(selected),'counts':output['counts'],
                   'observations_or_author_groups':len({row['group']for row in selected}),'review_sha256':sha(destination)}))

if __name__=='__main__':main()
