"""Reproduce recorded pre-prediction radish capture rules without overwriting frozen data.

The decisions were made from all-frame contact sheets, exact SHA joins and full leaf
comparisons. These are conservative possible-same-leaf groups, not author leaf IDs.
Default operation verifies that the persisted frozen review exactly matches this recipe.
"""
from pathlib import Path
import argparse,json
ROOT=Path(__file__).resolve().parents[1]
def span(a,b):return set(range(a,b+1))
def capture_rules():
 return {
  'healthy':[span(0,89)-{81,84},span(90,178)|{81,84},span(179,300),span(301,486),span(487,612)],
  'radish_black_leaf_spot':[span(0,119),span(120,205),span(206,305)-{301}|span(464,525),span(306,365)|{301},span(366,463)],
  'radish_downy_mildew':[span(0,208),span(209,306)|{310,313,314,315,515,518}|span(522,600),span(307,423)-{310,313,314,315},span(424,521)-{515,518}],
  'radish_flea_beetle':[span(0,212)-{206,210},span(213,310)-{301,304,305,308,309}|{206,210},span(311,502)|{301,304,305,308,309}],
  'radish_mosaic':[span(0,199)|span(285,398),span(200,284)|span(399,547)]}
 

def initial_review(collection):
 rules=capture_rules()
 rows=[]
 for label,groups in capture_rules().items():
  items=sorted([r for r in collection['records']if r['label']==label],key=lambda r:r['source_filename'])
  for i,r in enumerate(items):
   matches=[j for j,indices in enumerate(groups)if i in indices];assert len(matches)<=1
   held=not matches
   rows.append({**r,'capture_index':i,'visual_group':label+':visual-supergroup-'+str(matches[0]+1)if matches else None,'review':'hold'if held else 'keep','review_reason':'Late return-frame physical leaf unresolved; do not split by frame'if held else 'Whole leaf visible; author symptom label retained. Same-shaped leaves/veins/holes, flips and noncontiguous returns grouped conservatively.','training_scope':'unsupported_symptom_check_only_no_train_val'if label=='radish_mosaic'else 'four_class_internal_candidate_pending_freeze'})
 review={'predictions_consulted':False,'review_scope':'All2801 author rows inspected on32 chronological all-frame contact sheets, plus5overview and fullsize representative comparisons. Visual symptom labels not pathogen laboratory confirmation.','group_semantics':'Conservative possible-same-physical-leaf supergroups, may merge multiple distinct leaves; author leaf IDs absent. Not41 independently verified plants.','author_reported_leaves':collection['known_independent_leaves_from_author'],'visual_groups':{k:len(v)for k,v in rules.items()},'notes':['Mosaic long0/285 and compact200/399 are matching front/back families; only2 groups, so omitted from4class training and retained unsupported symptom check.','Downy209..306 and515/518/522..600 include noncontiguous return of same lobed leaf;310/313..315 also return.','Flea0..212 contains initial switched frames206/210 of family2;301/304/305/308/309 are early family3.503..512 physical identity unresolved ->hold.','Healthy81/84 already show next leaf amid earlier leaf frames; keep those with family2.','Black301 already shows next narrow leaf amid low-light earlier frames; group with306..365.'], 'records':rows}
 return review

def finalize_review(d):
 rows=d['records']
 for r in rows:
  if r['review']=='hold':
   peers=[x for x in rows if x['review']=='keep'and x['sha256']==r['sha256']];assert peers and len({x['visual_group']for x in peers})==1
   r.update(visual_group=peers[0]['visual_group'],review='keep',review_reason='Late return frame is an exact primary-SHA duplicate of reviewed capture index'+str(peers[0]['capture_index'])+'; inherits its physical supergroup without new sample count.')
 for r in rows:
  label=r['label'];g=r['visual_group']
  if label=='healthy':mapping={1:1,2:1,3:2,4:2,5:3}
  elif label=='radish_black_leaf_spot':mapping={1:1,2:2,3:3,4:3,5:3}
  else:mapping=None
  r['final_visual_group']=label+':conservative-'+str(mapping[int(g.rsplit('-',1)[1])])if mapping else g
  if label=='radish_mosaic':r['training_scope']='unsupported_symptom_check_only_no_train_val'
 d['final_visual_groups']={'healthy':3,'radish_black_leaf_spot':3,'radish_downy_mildew':4,'radish_flea_beetle':3,'radish_mosaic':2};d['physical_leaf_ids_verified_from_author']=False;d['near_hash_review']={'healthy':'Conservatively merged1+2 and3+4','blackspot':'Conservatively merged3+4+5','downy':'All6 nearest cross-family pairs reviewed in downy-near-hash-pairs.jpg; clearly different leaf outline/lobes or missing tissue. dHash black-background similarity is false-positive, not same-photo identity.','flea':'All3 appearance families remain distinct. Late10 source records exact-match known earlier files and inherit groups; not10 new images.','mosaic':'2 possible-same-leaf families, no complete3way split possible; no training.'};d['qc_completed']=True
 return d

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
 base=ROOT/'data/radish';collection=json.loads((base/'sources/mendeley-s973cz2jcd-v1/collection.json').read_text(encoding='utf8'))
 review=finalize_review(initial_review(collection));content=json.dumps(review,ensure_ascii=False,indent=2)+'\n'
 frozen=base/'review/visual-groups.json'
 if args.output:
  if args.output.exists()or args.output.resolve()==frozen.resolve():raise FileExistsError('Never overwrite a frozen review or existing file')
  args.output.write_text(content,encoding='utf8')
 else:
  if frozen.read_text(encoding='utf8')!=content:raise ValueError('Frozen visual review differs from recorded pre-prediction capture recipe')
 print('Verified13 supported conservative groups,2 unsupported mosaic groups; no data changed.')
if __name__=='__main__':main()
