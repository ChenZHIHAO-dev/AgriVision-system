"""Freeze a four-class radish disease/pest pilot using conservative possible-same-leaf groups.

Mosaic has only2 defensible groups and is retained outside training. Original JPEGs are referenced,
not copied. All decisions precede predictions; do not overwrite the prepared manifest.
"""
from __future__ import annotations
import csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from ml.agrivision_ml.train import read_manifest
from ml.agrivision_ml.preprocessing.manifest import MANIFEST_FIELDS,manifest_rows
from ml.agrivision_ml.preprocessing.splits import split_single_label_groups
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data/radish';OUT=BASE/'prepared'
LABEL_NAMES={'healthy':'未发现本模型已支持病虫害的明显特征','radish_black_leaf_spot':'萝卜叶片黑斑（来源标签）','radish_downy_mildew':'萝卜霜霉病参考','radish_flea_beetle':'萝卜跳甲取食痕参考'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(path,rows,fields):
 with path.open('w',encoding='utf-8-sig',newline='')as f:writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def freeze():
 if(OUT/'manifest.csv').exists():raise FileExistsError('Radish prepared manifest already frozen; use a separate new recipe')
 review_path=BASE/'review/visual-groups.json';review=json.loads(review_path.read_text(encoding='utf8'));assert review['qc_completed']and not review['predictions_consulted']
 rows=[r for r in review['records']if r['review']=='keep'];by_sha=defaultdict(list)
 for r in rows:by_sha[r['sha256']].append(r)
 unique=[]
 for digest,items in by_sha.items():
  assert len({r['label']for r in items})==1 and len({r['final_visual_group']for r in items})==1
  row=dict(min(items,key=lambda r:r['source_filename']));assert sha(ROOT/row['path'])==digest
  row['all_primary_source_ids']=[r['id']for r in items];row['all_source_filenames']=[r['source_filename']for r in items];unique.append(row)
 groups=defaultdict(list)
 for r in sorted(unique,key=lambda r:(r['label'],r['source_filename'])):groups[r['final_visual_group']].append(r)
 supported=[groups[name]for name in sorted(groups)if groups[name][0]['label']in LABEL_NAMES];outside=[groups[name]for name in sorted(groups)if groups[name][0]['label']not in LABEL_NAMES]
 manifest=manifest_rows(split_single_label_groups(supported,list(LABEL_NAMES),42));diagnostic=manifest_rows((cluster,'test')for cluster in outside);lookup={r['path']:r for r in unique}
 assert not({r['sha256']for r in manifest}&{r['sha256']for r in diagnostic})
 OUT.mkdir(parents=True,exist_ok=True);table(OUT/'manifest.csv',manifest,MANIFEST_FIELDS);table(OUT/'unsupported-mosaic.csv',diagnostic,MANIFEST_FIELDS)
 save(OUT/'labels.json',{'crop':'radish','labels':LABEL_NAMES,'scope':'author-labelled detached radish leaf symptom/pest reference; not pathogen confirmation or root/cultivar recognition'})
 fields=['path','label','group','sha256','split','source','source_label','source_url','license','author','source_filename','id','capture_index','final_visual_group','all_primary_source_ids','all_source_filenames','review','review_reason']
 def sources(items):return[{**lookup[r['path']],**r,'all_primary_source_ids':json.dumps(lookup[r['path']]['all_primary_source_ids']),'all_source_filenames':json.dumps(lookup[r['path']]['all_source_filenames'])}for r in items]
 table(OUT/'sources.csv',sources(manifest),fields);table(OUT/'unsupported-mosaic-sources.csv',sources(diagnostic),fields);read_manifest(OUT/'manifest.csv')
 counts={label:{split:sum(r['label']==label and r['split']==split for r in manifest)for split in ['train','val','test']}for label in LABEL_NAMES};group_counts={label:{split:len({r['group']for r in manifest if r['label']==label and r['split']==split})for split in ['train','val','test']}for label in LABEL_NAMES}
 report={'task':'radish_leaf_symptom_classification','role':'internal development candidate dataset; no existing model or data changed','data_root':'.','seed':42,'source_rows':len(rows),'unique_primary_sha':len(unique),'supported_images':len(manifest),'counts':counts,'groups':group_counts,'source_conservative_groups':len(supported),'unsupported_mosaic_images':len(diagnostic),'unsupported_mosaic_groups':len(outside),'mosaic_training':False,'image_policy':'Original author JPEGs byte-matched primarySHA via pinned AgML transport; EXIF handled by shared decoder. No copied/resized training image tree.','source_paper_leaf_count':review['author_reported_leaves'],'physical_leaf_ids_verified_from_author':False,'limitations':['Only13 conservative possible-same-leaf groups for4classes; val/test each1group/class. Multiple correlated frames do not add independent leaves.','Black velvet laboratory background; not domestic field validation or specific white-radish cultivar proof.','Black leaf spot retains source symptom label, no automatic Alternaria/Xanthomonas pathogen claim. Flea is pest damage, healthy is author fresh reference.','Mosaic omitted because only2 conservative groups after front/back merge; unknown-symptom check, not an extra supported disease.','Near dHash flags are reviewed conservatively: healthy/black merged,6downy cross-family pairs are visibly different leaves.'], 'manifest_sha256':sha(OUT/'manifest.csv'),'sources_sha256':sha(OUT/'sources.csv'),'labels_sha256':sha(OUT/'labels.json'),'review_sha256':sha(review_path),'input_code_sha256':{p.relative_to(ROOT).as_posix():sha(p)for p in [Path(__file__),ROOT/'scripts/collect_radish_disease.py',ROOT/'scripts/review_radish_disease.py',ROOT/'ml/agrivision_ml/preprocessing/groups.py',ROOT/'ml/agrivision_ml/preprocessing/splits.py']}}
 save(OUT/'manifest.report.json',report);print(json.dumps({k:report[k]for k in ['supported_images','counts','groups','unsupported_mosaic_images','manifest_sha256','sources_sha256']},ensure_ascii=True),flush=True)
if __name__=='__main__':freeze()
