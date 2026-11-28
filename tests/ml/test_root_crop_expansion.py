"""The expansion references frozen images instead of rewriting or copying them."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scripts import prepare_root_crop_expansion as prep


def write_table(path,rows,fields):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def photo(path,seed):
 path.parent.mkdir(parents=True,exist_ok=True)
 Image.fromarray(np.random.default_rng(seed).integers(0,256,(96,96,3),dtype=np.uint8)).save(path)
 return hashlib.sha256(path.read_bytes()).hexdigest()


def test_expansion_keeps_original_paths_hashes_and_split_assignments(tmp_path,monkeypatch):
 root=tmp_path;old=root/'data/crop-identification/prepared';base=root/'data/crop-identification/expansion';out=base/'prepared'
 for name,value in [('ROOT',root),('OLD',old),('BASE',base),('OUT',out)]:monkeypatch.setattr(prep,name,value)
 old_rows=[]
 for i,(label,part)in enumerate((label,part)for label in ['wheat','maize']for part in ['train','val','test']):
  rel=f'{label}/{i}.jpg';sha=photo(old/'images'/rel,i)
  old_rows.append({'path':rel,'label':label,'group':f'old:{i}','sha256':sha,'split':part})
 write_table(old/'manifest.csv',old_rows,prep.MANIFEST_FIELDS)
 (old/'labels.json').write_text(json.dumps({'task':'crop_identification','labels':{'wheat':'Wheat','maize':'Maize'}}))
 (old/'sources.csv').write_text('path,source\n',encoding='utf-8')
 before={p.name:p.read_bytes()for p in old.iterdir()if p.is_file()}
 images=[]
 for i,label in enumerate(['carrot','radish']):
  for number in range(8):
   path=base/f'sources/inaturalist/images/{label}/{number}.jpg';photo(path,20+i*10+number)
   images.append({'id':f'{label}-{number}','label':label,'path':str(path.relative_to(root)),'source':'inaturalist-cultivated-roots','group':f'new:{label}:{number}','review':'source_labels_internal_candidate','license':'https://creativecommons.org/licenses/by/4.0/'})
 (base/'review').mkdir(parents=True)
 (base/'review/collection.json').write_text(json.dumps({'images':images}))
 prep.prepare()
 assert before=={p.name:p.read_bytes()for p in old.iterdir()if p.is_file()}
 combined=prep.read_manifest(out/'manifest.csv')
 for row in old_rows:
  assert {**row,'path':'crop-identification/prepared/images/'+row['path']}in combined
 assert not (out/'images/wheat').exists()
 assert not (out/'images/maize').exists()
 for label in ['carrot','radish']:
  assert {r['split']for r in combined if r['label']==label}=={'train','val','test'}
 with pytest.raises(FileExistsError):prep.prepare()
